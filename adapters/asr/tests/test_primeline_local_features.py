"""Real pinned-preprocessor differentials; no synthetic feature/session fallback.

Run in an environment containing onnx, onnxruntime and onnx-asr 0.12.0. These
small model-free probes do not load NeMo or the primeLine ASR checkpoint.
"""
from importlib.resources import as_file, files
from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from primeline_local_features import BoundedNemoPreprocessor, FEATURE_GRAPH, SAMPLE_CORE_FRAMES
from primeline_local_feature_export import export_feature_graph


@pytest.fixture(scope="module")
def feature_paths(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    package = pytest.importorskip("onnx_asr.preprocessors")
    root = tmp_path_factory.mktemp("primeline-real-features")
    with as_file(files(package).joinpath("data", "nemo128.onnx")) as source:
        metadata = export_feature_graph(root, source)
        yield root, source, metadata


@pytest.fixture(scope="module")
def feature_backends(feature_paths):
    import onnxruntime as ort
    from onnx_asr.preprocessors.numpy_preprocessor import NemoPreprocessorNumpy
    from onnx_asr.preprocessors.preprocessor import OnnxPreprocessor

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    directory, _, _ = feature_paths
    return (BoundedNemoPreprocessor(directory, sess_options=options),
            NemoPreprocessorNumpy("nemo128"),
            OnnxPreprocessor("nemo128", {"sess_options": options,
                                         "providers": ["CPUExecutionProvider"]}))


def signal(samples):
    rng = np.random.default_rng(samples + 91)
    value = rng.standard_normal(samples).astype(np.float32) * np.float32(0.025)
    if samples:
        time = np.arange(samples, dtype=np.float32) / np.float32(16000)
        value += np.float32(0.1) * np.sin(time * np.float32(2 * np.pi * 431))
        value[0] += np.float32(0.7)
        value[-1] -= np.float32(0.9)
    return value[None, :]


def assert_reference(actual, expected):
    features, lengths = actual
    reference, reference_lengths = expected
    np.testing.assert_array_equal(lengths, reference_lengths)
    assert features.shape == reference.shape
    assert features.dtype == reference.dtype == np.float32
    # A numerical diagnostic only: granted-slot boundary probes observed at most
    # 8.06e-5 absolute error. This threshold leaves headroom for low-variance
    # bins and different FP32 STFT/ReduceSum kernels, not transcript quality.
    # Token/anchor and canonical output comparisons remain separate gates.
    np.testing.assert_allclose(features, reference, atol=5e-4, rtol=5e-4, equal_nan=True)
    assert np.count_nonzero(features[:, :, int(lengths[0]):]) == 0


@pytest.mark.parametrize("samples", [0, 1, 159, 160, 319, 320, 399, 400, 511, 512, 513,
                                    SAMPLE_CORE_FRAMES * 160 - 1,
                                    SAMPLE_CORE_FRAMES * 160,
                                    SAMPLE_CORE_FRAMES * 160 + 1,
                                    SAMPLE_CORE_FRAMES * 160 + 511])
def test_true_edges_hop_floor_and_core_boundaries(feature_backends, samples):
    bounded, original_numpy, original_onnx = feature_backends
    waveform = signal(samples)
    lengths = np.array([samples], dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        actual = bounded(waveform, lengths)
        assert_reference(actual, original_numpy(waveform, lengths))
        assert_reference(actual, original_onnx(waveform, lengths))
    assert actual[0].shape == (1, 128, samples // 160 + 1)


def test_context_preemphasis_and_global_not_chunk_normalization(feature_backends):
    bounded, original_numpy, original_onnx = feature_backends
    boundary = SAMPLE_CORE_FRAMES * 160
    waveform = signal(2 * boundary + 971)
    waveform[:, :boundary] *= np.float32(0.03)
    waveform[:, boundary:] *= np.float32(3.0)
    for offset in (-321, -320, -257, -256, -255, -1, 0, 1, 255, 256, 319, 320):
        waveform[0, boundary + offset] += np.float32((offset % 7 - 3) * 0.2)
    lengths = np.array([waveform.shape[1]], dtype=np.int64)
    actual = bounded(waveform, lengths)
    assert_reference(actual, original_numpy(waveform, lengths))
    assert_reference(actual, original_onnx(waveform, lengths))


@pytest.mark.parametrize("valid_samples", [0, 1, 159, 160, 321, SAMPLE_CORE_FRAMES * 160 + 117])
def test_length_mask_and_mutated_truncated_tail(feature_backends, valid_samples):
    bounded, original_numpy, original_onnx = feature_backends
    waveform = signal(valid_samples + 833)
    altered = waveform.copy()
    altered[:, valid_samples:] = np.float32(1000.0)
    lengths = np.array([valid_samples], dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        actual = bounded(waveform, lengths)
        mutated = bounded(altered, lengths)
        np.testing.assert_array_equal(actual[0], mutated[0])
        for original in (original_numpy, original_onnx):
            assert_reference(actual, original(waveform, lengths))
            assert_reference(mutated, original(altered, lengths))


def test_silence_retains_original_float32_global_statistics(feature_backends):
    bounded, original_numpy, _ = feature_backends
    waveform = np.zeros((1, 3 * SAMPLE_CORE_FRAMES * 160 + 97), dtype=np.float32)
    lengths = np.array([waveform.shape[1]], dtype=np.int64)
    # Roundoff in the original mean can be amplified by its tiny variance;
    # float64 block moments or separately normalized chunks change this case.
    np.testing.assert_array_equal(bounded(waveform, lengths)[0], original_numpy(waveform, lengths)[0])


def test_actual_fft_work_extent_and_progress(feature_paths):
    directory, _, _ = feature_paths
    events = []
    bounded = BoundedNemoPreprocessor(directory, progress=events.append)
    actual_session = bounded._logmel
    extents = []

    class ObservedSession:
        def run(self, outputs, inputs):
            extents.append(inputs["waveforms"].shape[1])
            return actual_session.run(outputs, inputs)

    bounded._logmel = ObservedSession()
    samples = 3 * SAMPLE_CORE_FRAMES * 160 + 409
    waveform = signal(samples)
    bounded(waveform, np.array([samples], dtype=np.int64))
    assert len(extents) == 4
    assert max(extents) <= SAMPLE_CORE_FRAMES * 160 + 416
    assert max(extents) < samples
    assert events[0]["stage"] == "features_logmel" and events[0]["completed"] == 0
    assert events[0]["total"] == len(extents)
    normalized = [event for event in events if event["stage"] == "features_normalize"]
    assert normalized[0]["completed"] == 0
    assert normalized[-1]["completed"] == normalized[-1]["total"] == 2 * len(extents)
    assert events[-1] == {"stage": "features_complete", "completed": 1, "total": 1,
                          "feature_frames": samples // 160 + 1, "valid_frames": samples // 160}
    assert all(set(event) == {"stage", "completed", "total", "feature_frames", "valid_frames"}
               for event in events)


def test_export_rejects_mutated_source_graph(feature_paths, tmp_path):
    _, source, _ = feature_paths
    altered = tmp_path / "mutated-source.onnx"
    altered.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="does not match pinned"):
        export_feature_graph(tmp_path / "derived", altered)
    assert not (tmp_path / "derived" / FEATURE_GRAPH).exists()
