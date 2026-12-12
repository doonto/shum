import itertools
import tracemalloc

import pytest

from alignment.backends import LocalBackend, load_checkpoint
from alignment.core import AlignmentError, forced_lcs


def original_lcs(a, b, max_cells=1_000_000):
    n, m = len(a), len(b)
    if (n + 1) * (m + 1) > max_cells:
        raise AlignmentError("cell budget")
    suffix = [[0] * (m + 1) for _ in range(n + 1)]
    prefix = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            suffix[i][j] = max(suffix[i+1][j], suffix[i][j+1],
                               1+suffix[i+1][j+1] if a[i] == b[j] else 0)
    ranks, possible = {}, set()
    for i in range(n):
        for j in range(m):
            prefix[i+1][j+1] = max(prefix[i][j+1], prefix[i+1][j],
                                   prefix[i][j]+1 if a[i] == b[j] else 0)
            if a[i] == b[j] and prefix[i][j]+1+suffix[i+1][j+1] == suffix[0][0]:
                rank = prefix[i][j]+1
                ranks.setdefault(rank, []).append((i, j))
                possible.add(i)
    return {pairs[0][0]: pairs[0][1] for pairs in ranks.values() if len(pairs) == 1}, possible


def test_lcs_exact_original_unicode_repetitions_and_empty():
    sequences = [p for n in range(4) for p in itertools.product(("a", "ä", "я"), repeat=n)]
    for a, b in itertools.product(sequences, repeat=2):
        assert forced_lcs(a, b) == original_lcs(a, b)


def test_lcs_budget_unchanged():
    assert forced_lcs("", "", 1) == ({}, set())
    assert forced_lcs("ä", "ä", 4) == ({0: 0}, {0})
    with pytest.raises(AlignmentError, match="not truncated"):
        forced_lcs("ä", "ä", 3)


def test_lcs_rolling_prefix_memory():
    def peak(function):
        tracemalloc.start()
        try:
            assert function("a" * 250, "b" * 250) == ({}, set())
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peak(forced_lcs) < peak(original_lcs) * 0.65


def test_meta_checkpoint_exact_forward_and_no_random_initialization():
    torch = pytest.importorskip("torch")
    def model():
        module = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4))
        module.register_buffer("identity", torch.ones(1))
        return module.eval()
    baseline = model()
    state = baseline.state_dict()
    rng = torch.get_rng_state().clone()
    with torch.device("meta"):
        optimized = model()
    assert torch.equal(rng, torch.get_rng_state())
    load_checkpoint(optimized, state)
    assert not any(t.is_meta for t in (*optimized.parameters(), *optimized.buffers()))
    values = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    with torch.inference_mode():
        assert torch.equal(baseline(values), optimized(values))


def test_meta_checkpoint_missing_empty_and_unmaterialized_fail():
    torch = pytest.importorskip("torch")
    with torch.device("meta"):
        model = torch.nn.Linear(2, 3)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint(model, {})
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_checkpoint(model, {"weight": torch.empty(0), "bias": torch.empty(3)})
    with pytest.raises(AlignmentError, match="unmaterialized"):
        load_checkpoint(model, model.state_dict())


@pytest.fixture
def bounded_backend(monkeypatch):
    import sys
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    monkeypatch.setattr("alignment.backends.memory_guard", lambda minimum: None)
    vad_calls = []
    def speech(waveform, options):
        vad_calls.append(len(waveform))
        return [{"start": 0, "end": len(waveform)}]
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", SimpleNamespace(
        VadOptions=lambda **options: options, get_speech_timestamps=speech))
    class Encoder(torch.nn.Module):
        calls = 0
        def forward(self, waveform):
            self.calls += 1
            frames = (waveform.shape[1]-400)//320+1
            scores = torch.zeros((1, frames, 2))
            scores[:, :, 1] = 1
            return scores, None
    backend = LocalBackend.__new__(LocalBackend)
    backend.torch, backend.model = torch, Encoder()
    backend.resources, backend.limits = {}, {"min_available_bytes": 1}
    backend.vocabulary = {"<blank>": 0, "a": 1}
    backend.whisper_resource, backend.whisper = None, None
    backend.xlsr_resource, backend.xlsr_model = {"languages": ["de"]}, None
    backend.window_count, backend.range_identity, backend.speech_regions = 0, None, []
    backend.progress = None
    return backend, vad_calls


def test_consecutive_exact_range_reuses_only_encoders_and_resets_metrics(bounded_backend):
    backend, vad_calls = bounded_backend
    audio, window = b"\0\0"*16000, [0, 1]
    identity = ("whole-audio", (16000, 32000), 0, 2, (1, 2))
    first = backend.encode(audio, "whole-audio", window, range_identity=identity)
    waveform, emissions = backend.waveform, backend.emissions
    backend.xlsr_emissions, backend.xlsr_greedy = object(), [{"text": "independent"}]
    backend.xlsr_model, backend.whisper, backend.whisper_encoded = object(), object(), object()
    alternate, whisper = backend.xlsr_emissions, backend.whisper_encoded
    decoded = []
    def decode(units):
        decoded.append(units)
        return units, backend.xlsr_greedy
    backend._xlsr_align_units = decode
    second = backend.encode(audio, "whole-audio", window, range_identity=identity)
    assert first == second
    assert backend.model.calls == 1 and vad_calls == [16000]
    assert backend.waveform is waveform and backend.emissions is emissions
    assert backend.xlsr_emissions is alternate and backend.whisper_encoded is whisper
    assert backend.metrics["acoustic_window_reuse_calls"] == 1
    for name in ("mms_encoder_calls", "whisper_encoder_calls", "xlsr_encoder_calls",
                 "mms_model_load_calls", "whisper_model_load_calls", "xlsr_model_load_calls"):
        assert backend.metrics[name] == 0
    assert backend.metrics["resident_models"] == {"mms": True, "whisper": True, "xlsr": True}
    assert backend.xlsr_align([{"text": "first"}])[0] == [{"text": "first"}]
    assert backend.xlsr_align([{"text": "second"}])[0] == [{"text": "second"}]
    assert decoded == [[{"text": "first"}], [{"text": "second"}]]
    assert backend.metrics["xlsr_encoder_calls"] == 0


@pytest.mark.parametrize("changed", [
    ("other-audio", (16000, 32000), 0, 2, (1, 2)),
    ("whole-audio", (0, 16000), 0, 2, (0, 1)),
    ("whole-audio", (16000, 32000), 1, 2, (2, 3)),
    ("whole-audio", (16000, 32000), 0, 3, (1, 2)),
])
def test_equal_local_duration_never_collides_across_source_ranges(bounded_backend, changed):
    backend, vad_calls = bounded_backend
    identity = ("whole-audio", (16000, 32000), 0, 2, (1, 2))
    audio = b"\0\0"*16000
    backend.encode(audio, "whole-audio", [0, 1], range_identity=identity)
    backend.encode(audio, changed[0], [0, 1], range_identity=changed)
    assert backend.model.calls == 2 and vad_calls == [16000, 16000]
    assert backend.metrics["mms_encoder_calls"] == 1
    # Returning to a prior range is a miss: the cache holds exactly one resident window.
    backend.encode(audio, "whole-audio", [0, 1], range_identity=identity)
    assert backend.model.calls == 3


def test_legacy_request_never_reuses_a_range_encoding(bounded_backend):
    backend, vad_calls = bounded_backend
    audio = b"\0\0"*16000
    identity = ("whole-audio", (16000, 32000), 0, 2, (1, 2))
    backend.encode(audio, "whole-audio", [0, 1], range_identity=identity)
    backend.encode(audio, "whole-audio", [0, 1])
    backend.encode(audio, "whole-audio", [0, 1])
    assert backend.model.calls == 3 and vad_calls == [16000]*3
    assert backend.metrics["mms_encoder_calls"] == 1
    assert backend.range_identity is None
