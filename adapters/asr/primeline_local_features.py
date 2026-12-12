"""Bounded working buffers for one whole-source primeLine feature sequence.

The derived graph retains the pinned ONNX-asr log-mel calculation. Internal
sample windows are FFT work units, not ASR chunks: normalization remains global
and the caller receives one feature sequence for its uninterrupted decoder.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

FEATURE_GRAPH = "features-logmel.onnx"
SOURCE_GRAPH_SHA256 = "5b4a84c52eeaa615dc46d781cc7e4598f9b432184831d57493c48adcd01371a9"
SAMPLE_CORE_FRAMES = 2048
FEATURES_PROFILE = {
    "version": 1,
    "source": "onnx-asr-0.12.0/nemo128.onnx",
    "source_graph_sha256": SOURCE_GRAPH_SHA256,
    "sample_rate": 16000,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "window": "symmetric_hann_centered_in_fft",
    "padding": "zero_256_at_true_source_edges",
    "preemphasis": 0.97,
    "mel_bins": 128,
    "log_guard": 2**-24,
    "feature_length": "floor(valid_samples/160)",
    "physical_frames": "floor(physical_samples/160)+1",
    "normalization": "global_masked_mean_unbiased_variance_std_plus_1e-5",
    "moment_accumulation": "float32_time_order_mean_and_squared_deviation_sums",
    "core_frames": SAMPLE_CORE_FRAMES,
    "left_context_frames": 2,
    "dtype": "float32",
    "batch": 1,
}


class BoundedNemoPreprocessor:
    """ONNX-asr Preprocessor protocol, with duration-independent FFT scratch.

    Only the input waveform and the final feature matrix grow with duration.
    The source graph's STFT and mel temporaries see at most one core plus its
    sample context. Global moments use bounded scratch and the original NumPy
    time-ordered float32 sums. The extracted ONNX STFT still need not be bitwise
    identical to NumPy's FFT; compare actual features and decoded output.
    """

    def __init__(self, directory: str | Path, *, sess_options: Any = None,
                 progress: Callable[[dict[str, Any]], None] | None = None):
        import onnxruntime as ort

        if sess_options is None:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = 1
            sess_options.inter_op_num_threads = 1
            sess_options.enable_cpu_mem_arena = False
            sess_options.enable_mem_pattern = False
        self._logmel = ort.InferenceSession(
            str(Path(directory) / FEATURE_GRAPH), sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        if self._logmel.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("bounded primeLine features require CPUExecutionProvider")
        self._progress = progress

    def _report(self, stage: str, completed: int, total: int, *,
                feature_frames: int, valid_frames: int) -> None:
        if self._progress is not None:
            self._progress({"stage": stage, "completed": completed, "total": total,
                            "feature_frames": feature_frames, "valid_frames": valid_frames})

    def __call__(self, waveforms: np.ndarray,
                 waveforms_lens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (waveforms.dtype != np.float32 or waveforms.ndim != 2 or waveforms.shape[0] != 1
                or waveforms_lens.dtype != np.int64 or waveforms_lens.shape != (1,)):
            raise ValueError("bounded primeLine features require float32 [1,N] and int64 [1]")
        valid_samples = int(waveforms_lens[0])
        if not 0 <= valid_samples <= waveforms.shape[1]:
            raise ValueError("waveform length is outside its physical sample extent")
        hop, radius = FEATURES_PROFILE["hop_length"], FEATURES_PROFILE["n_fft"] // 2
        valid_frames = valid_samples // hop
        physical_frames = waveforms.shape[1] // hop + 1
        # Time-major storage matches the raw graph and avoids another whole-file
        # transpose/copy. ONNX-asr consumes the transposed view returned below.
        features = np.zeros((1, physical_frames, FEATURES_PROFILE["mel_bins"]), dtype=np.float32)
        lengths = np.array([valid_frames], dtype=np.int64)
        blocks = (valid_frames + SAMPLE_CORE_FRAMES - 1) // SAMPLE_CORE_FRAMES
        self._report("features_logmel", 0, blocks, feature_frames=physical_frames, valid_frames=valid_frames)
        for index, start in enumerate(range(0, valid_frames, SAMPLE_CORE_FRAMES)):
            stop = min(start + SAMPLE_CORE_FRAMES, valid_frames)
            # Starting two hop-aligned frames earlier leaves 64 samples before
            # the first kept FFT window. Consequently the graph's special first
            # preemphasis sample cannot leak into an internal window.
            sample_start = max(0, (start - FEATURES_PROFILE["left_context_frames"]) * hop)
            sample_stop = min(valid_samples, (stop - 1) * hop + radius)
            local = waveforms[:, sample_start:sample_stop]
            raw, _ = self._logmel.run(
                ["log_mel_spectrogram", "features_lens"],
                {"waveforms": local, "waveforms_lens": np.array([local.shape[1]], dtype=np.int64)},
            )
            offset = start - sample_start // hop
            core = raw[:, offset:offset + stop - start, :]
            if core.shape != (1, stop - start, FEATURES_PROFILE["mel_bins"]) or core.dtype != np.float32:
                raise ValueError("bounded feature graph returned an incompatible core")
            features[:, start:stop, :] = core
            self._report("features_logmel", index + 1, blocks,
                         feature_frames=physical_frames, valid_frames=valid_frames)
        self._report("features_normalize", 0, 2 * blocks,
                     feature_frames=physical_frames, valid_frames=valid_frames)
        if valid_frames:
            mean = np.divide(features[:, :valid_frames, :].sum(axis=1, dtype=np.float32),
                             valid_frames, dtype=np.float32)
            squared_sums = np.zeros(FEATURES_PROFILE["mel_bins"], dtype=np.float32)
            for index, start in enumerate(range(0, valid_frames, SAMPLE_CORE_FRAMES)):
                core = features[:, start:min(start + SAMPLE_CORE_FRAMES, valid_frames), :]
                np.subtract(core, mean, out=core)
                squared = np.square(core)
                # Carry the previous accumulator into cumsum's first row. This
                # preserves a whole-source, time-ordered float32 reduction, not
                # a sum of separately rounded chunk variances.
                squared[0, 0, :] += squared_sums
                np.cumsum(squared, axis=1, dtype=np.float32, out=squared)
                squared_sums[:] = squared[0, -1, :]
                self._report("features_normalize", index + 1, 2 * blocks,
                             feature_frames=physical_frames, valid_frames=valid_frames)
            # For a single valid frame, unbiased variance is undefined just as
            # in the original graph; preserve its NaNs instead of changing math.
            variance = np.divide(squared_sums, valid_frames - 1, dtype=np.float32)
            denominator = np.sqrt(variance) + np.float32(1e-5)
            for index, start in enumerate(range(0, valid_frames, SAMPLE_CORE_FRAMES)):
                core = features[:, start:min(start + SAMPLE_CORE_FRAMES, valid_frames), :]
                np.divide(core, denominator, out=core)
                self._report("features_normalize", blocks + index + 1, 2 * blocks,
                             feature_frames=physical_frames, valid_frames=valid_frames)
        self._report("features_complete", 1, 1,
                     feature_frames=physical_frames, valid_frames=valid_frames)
        return features.transpose(0, 2, 1), lengths
