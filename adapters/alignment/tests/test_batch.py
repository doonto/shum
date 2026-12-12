import json
import importlib.util
import os
from copy import deepcopy
from pathlib import Path
import sys
import wave
from types import SimpleNamespace

import pytest

from alignment.backends import LocalBackend, digest
from alignment.core import AlignmentError, text_hash
from alignment.worker import atomic_write, process_batch, run
from test_worker import Fake, RESOURCES, XlsrFake, metadata


PACKAGE_DIGESTS = [
    "0f47cfcef688f173c2250e9e084a11b41d28778c2fc8d92c2fce88c16987c1d1",
    "5660b64fe29ae5bd0126a3262c9d3e9eb62097d27ec76247cb3323e64156eb81",
    "9638b215df734e5392ee017af3362b799406f3bdf32b2fa8f30049ca373967ee",
    "b2b6477fedaa9d4f567cc936a05f63d8459384490931c59df068e194bba3fc1c",
    "d821dbed6c7826858acdd980e03a31d9376d4a4c6e75fa6f9f210ee864e470b1",
    "caa2ffab35f39c955019b417c74da20e4d74542b30f3c03c6a08c06bb1647bae",
    "c749d6e16bea3a2cb62dbf0ecfe4802a66ef81cfc6a5ee74e2b0f07404d37b41",
]


@pytest.mark.parametrize("language,text", [
    ("de", "ein"), ("de", "dialogs"), ("de", "dialog"),
    ("de", "dialogs dialogs"), ("ru", "ein"), ("ru", "привет"),
])
def test_exact_package_upgrade_outputs_and_cancellation(tmp_path, language, text):
    roots = os.environ.get("SHUM_ALIGNMENT_COMPATIBILITY_PACKAGES")
    if not roots:
        pytest.skip("requires immutable installed/profiling/progress/telemetry/inline/source-range package snapshots")
    import hashlib
    modules = []
    package_roots = roots.split(os.pathsep)
    if len(package_roots) == 6:
        package_roots.append(str(Path(__file__).resolve().parents[1]))
    for index, root in enumerate(package_roots):
        package = Path(root)
        hashes = {name: digest(package/name) for name in
                  sorted(["__init__.py", "worker.py", "core.py", "backends.py"])}
        assert hashlib.sha256(json.dumps(hashes, separators=(",", ":"),
                                        sort_keys=True).encode()).hexdigest() == PACKAGE_DIGESTS[index]
        name = f"alignment_compatibility_{index}"
        spec = importlib.util.spec_from_file_location(
            name, package/"__init__.py", submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules.append(__import__(name+".worker", fromlist=["worker"]))
    assert len(modules) == 7
    batch = batch_inputs(tmp_path)
    for entry in batch["requests"]:
        request = entry["request"]
        request["sources"][0].update(text=text, language=language, source_text_sha256=text_hash(text))
    resources = {**RESOURCES, "xlsr": {"languages": ["de"]}}
    batch["resources"] = resources
    legacy_entries = []
    for index, entry in enumerate(batch["requests"]):
        path = tmp_path/f"legacy-{index}.request.json"
        path.write_text(json.dumps(entry["request"]))
        legacy_entries.append({**entry, "request": str(path)})
    legacy_batch = {"schema_version": 1, "requests": legacy_entries}
    class CompatibleFake(XlsrFake):
        def __init__(self, resource, limits, progress=None):
            super().__init__(resource, limits)
            self.progress = progress
        def encode(self, audio, sha, window):
            if self.progress:
                self.progress("mms_encoder")
            return super().encode(audio, sha, window)
        def xlsr_align(self, units):
            if self.progress:
                self.progress("xlsr_encoder")
            return super().xlsr_align(units)
    outputs = []
    encoded_outputs = []
    for index, worker in enumerate(modules):
        callbacks = []
        kwargs = {"progress": callbacks.append} if index >= 2 else {}
        def events(factory):
            if index < 4:
                return worker.process_batch(legacy_batch, resources, factory, **kwargs)
            return worker.process_batch(batch, factory, **kwargs)
        if index:
            core = __import__(worker.__package__+".core", fromlist=["Profile"])
            with core.Profile(2):
                completions = list(events(CompatibleFake))
        else:
            completions = list(events(CompatibleFake))
        outputs.append([event["output_sha256"] for event in completions])
        encoded_outputs.append([Path(entry["output"]).read_bytes() for entry in batch["requests"]])
        result = json.loads(Path(batch["requests"][0]["output"]).read_text())
        assert result["metrics"]["xlsr_encoder_calls"] == int(language == "de" and text != "ein")
        if index >= 2:
            assert any(event.get("operation") == "xlsr_encoder" for event in callbacks) == (
                language == "de" and text != "ein")
        class CancelledFake(CompatibleFake):
            def encode(self, *args):
                raise KeyboardInterrupt
        before = [Path(entry["output"]).read_bytes() for entry in batch["requests"]]
        with pytest.raises(KeyboardInterrupt) as error:
            next(events(CancelledFake))
        assert error.value.batch_key == "window-0"
        assert [Path(entry["output"]).read_bytes() for entry in batch["requests"]] == before
        class CancelledSecondFake(CompatibleFake):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.windows = 0
            def encode(self, *args):
                self.windows += 1
                if self.windows == 2:
                    raise KeyboardInterrupt
                return super().encode(*args)
        Path(batch["requests"][1]["output"]).unlink()
        iterator = events(CancelledSecondFake)
        assert next(iterator)["output_sha256"] == outputs[-1][0]
        with pytest.raises(KeyboardInterrupt) as error:
            next(iterator)
        assert error.value.batch_key == "window-1"
        assert Path(batch["requests"][0]["output"]).read_bytes() == before[0]
        assert not Path(batch["requests"][1]["output"]).exists()
    assert all(output == outputs[0] for output in outputs)
    assert all(output == encoded_outputs[0] for output in encoded_outputs)


def batch_inputs(tmp_path):
    entries = []
    for i, frames in enumerate((32000, 48000)):
        audio = tmp_path/f"{i}.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\0\0"*frames)
        duration = frames/16000
        request = {"schema_version": 1, "audio": {"path": str(audio), "sha256": digest(audio),
                   "local_window": [0, duration], "global_offset": 0, "global_window": [0, duration]},
                   "sources": [{"source_id": "same-source", "text": "ein", "language": "de",
                                "source_text_sha256": text_hash("ein")}]}
        entries.append({"key": f"window-{i}", "request": request, "output": str(tmp_path/f"{i}.result.json")})
    return {"schema_version": 2, "resources": deepcopy(RESOURCES), "requests": entries}


class PersistentFake(Fake):
    loads = 0
    hashes = []
    def __init__(self, resources, limits):
        super().__init__(resources, limits)
        PersistentFake.loads += 1

    def encode(self, audio, sha, window):
        PersistentFake.hashes.append(sha)
        self.metrics = {"mms_encoder_calls": 1, "recognition_calls": 0}
        spelling = "ein" if window[1] == 2 else "kein"
        return [{"character": c, "frames": [10+i, 11+i]} for i, c in enumerate(spelling)], [
            {"start": 0, "end": window[1]}]

class ProgressFake(PersistentFake):
    def __init__(self, resources, limits, progress):
        super().__init__(resources, limits)
        self.progress = progress
        progress("mms_load")

    def encode(self, audio, sha, window):
        for _ in range(1000):
            self.progress("mms_encoder")
        self.progress("vad")
        return super().encode(audio, sha, window)

    def align(self, units, language):
        self.progress("mms_decode")
        return super().align(units, language)


def test_progress_operational_only_bounded_keyed_and_identical_hashes(tmp_path):
    batch = batch_inputs(tmp_path)
    baseline = list(process_batch(batch, PersistentFake))
    progress = []
    actual = list(process_batch(batch, ProgressFake, progress=progress.append))
    assert actual == baseline
    deterministic = {"lcs", "mms_gate", "xlsr_gate", "cross_unit_gate"}
    assert [event for event in progress if event["event"] == "progress"
            and event["operation"] not in deterministic] == [
        {"event": "progress", "key": key, "operation": operation}
        for key, operations in [
            ("window-0", ["mms_load", "mms_encoder", "vad", "mms_decode"]),
            ("window-1", ["mms_encoder", "vad", "mms_decode"])]
        for operation in operations]
    metrics = [event for event in progress if event["event"] == "metrics"]
    assert [event["key"] for event in metrics] == ["window-0", "window-1"]
    assert sum(event["operations"]["window"]["calls"] for event in metrics) == 2
    assert not any("xlsr" in event.get("operation", "") for event in progress)


def test_progress_failure_never_becomes_completion(tmp_path):
    batch = batch_inputs(tmp_path)
    def cancel(event):
        raise KeyboardInterrupt
    events = process_batch(batch, ProgressFake, progress=cancel)
    with pytest.raises(KeyboardInterrupt) as error:
        next(events)
    assert error.value.batch_key == "window-0"
    assert all(not Path(entry["output"]).exists() for entry in batch["requests"])


def test_progress_cli_flushes_machine_stdout_before_completion(tmp_path, monkeypatch, capsys):
    import alignment.worker as worker
    batch = batch_inputs(tmp_path)
    batch_path = tmp_path/"batch.json"
    batch_path.write_text(json.dumps(batch))
    actual = worker.process_batch
    def process(b, **kwargs):
        def progress(event):
            if event["key"] == "window-0":
                assert not Path(batch["requests"][0]["output"]).exists()
            kwargs["progress"](event)
        return actual(b, ProgressFake, **{**kwargs, "progress": progress})
    monkeypatch.setattr(worker, "process_batch", process)
    monkeypatch.setattr("sys.argv", ["worker", "--batch-request", str(batch_path), "--progress-events"])
    assert worker.main() == 0
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.splitlines()]
    assert events[0] == {"event": "progress", "key": "window-0", "operation": "mms_load"}
    assert [event["key"] for event in events if "output_sha256" in event] == ["window-0", "window-1"]
    assert captured.err == ""


def test_real_mms_decode_reports_only_executed_forced_path(monkeypatch):
    import alignment.backends as backends
    monkeypatch.setattr(backends, "memory_guard", lambda minimum: None)
    backend = LocalBackend.__new__(LocalBackend)
    backend.limits = {"min_available_bytes": 0}
    backend.language_codes = {"de": "deu"}
    backend.romanizer = SimpleNamespace(romanize_string=lambda text, lcode: text)
    backend.vocabulary = {"e": 1}
    backend.emissions = SimpleNamespace(shape=(10, 2))
    backend.aligner = lambda emissions, targets: [
        [SimpleNamespace(token=1, start=0, end=1, score=0.9)]]
    events = []
    backend.progress = events.append
    unit = {"text": "e", "byte_range": [0, 1]}
    backend.align([unit], "unknown")
    backend.align([], "de")
    assert events == []
    result = backend.align([unit], "de")
    assert events == ["mms_decode"]
    backend.progress = None
    assert backend.align([unit], "de") == result


def test_real_xlsr_decode_reports_only_executed_forced_path():
    backend = LocalBackend.__new__(LocalBackend)
    backend.xlsr_vocab = {"e": 1, "|": 2}
    backend.xlsr_blank = 0
    backend.xlsr_emissions = SimpleNamespace(shape=(10, 3), unsqueeze=lambda axis: "emissions")
    backend.xlsr_greedy = []
    backend.torch = SimpleNamespace(tensor=lambda value, dtype: value, int64="int64")
    backend.audio_module = SimpleNamespace(functional=SimpleNamespace(
        forced_align=lambda *args, **kwargs: ([[]], [[]]),
        merge_tokens=lambda *args, **kwargs: [
            SimpleNamespace(token=1, start=0, end=1, score=0.9)]))
    events = []
    backend.progress = events.append
    backend._xlsr_align_units([])
    backend._xlsr_align_units([{"text": "x", "byte_range": [0, 1]}])
    assert events == []
    unit = {"text": "e", "byte_range": [0, 1]}
    result = backend._xlsr_align_units([unit])
    assert events == ["xlsr_decode"]
    backend.progress = None
    assert backend._xlsr_align_units([unit]) == result


def test_batch_distinct_audio_models_reused_no_emission_leak(tmp_path):
    batch = batch_inputs(tmp_path)
    PersistentFake.loads, PersistentFake.hashes = 0, []
    events = list(process_batch(batch, PersistentFake))
    assert PersistentFake.loads == 1
    assert len(set(PersistentFake.hashes)) == 2
    results = [json.loads(Path(e["output"]).read_text()) for e in batch["requests"]]
    assert results[0]["sources"][0]["units"][0]["candidate_proposals"]
    assert not results[1]["sources"][0]["units"][0]["candidate_proposals"]
    for event, entry in zip(events, batch["requests"], strict=True):
        assert event == {"key": entry["key"], "output_sha256": digest(Path(entry["output"]))}
    assert all(r["metrics"]["mms_encoder_calls"] == 1 for r in results)


@pytest.mark.parametrize("failure", ["duplicate_key", "duplicate_output", "relative", "input_overwrite"])
def test_batch_preflight_before_models(tmp_path, failure):
    batch = batch_inputs(tmp_path)
    entries = batch["requests"]
    if failure == "duplicate_key":
        entries[1]["key"] = entries[0]["key"]
    elif failure == "duplicate_output":
        entries[1]["output"] = entries[0]["output"]
    elif failure == "relative":
        entries[1]["output"] = "relative.json"
    else:
        entries[1]["output"] = entries[0]["request"]["audio"]["path"]
    PersistentFake.loads = 0
    with pytest.raises(AlignmentError) as error:
        list(process_batch(batch, PersistentFake))
    assert hasattr(error.value, "batch_key")
    assert PersistentFake.loads == 0


@pytest.mark.parametrize("cancel", [False, True])
def test_batch_later_failure_preserves_completed_owned_cleanup(tmp_path, monkeypatch, cancel):
    import alignment.worker as worker
    batch = batch_inputs(tmp_path)
    events = process_batch(batch, PersistentFake)
    first = next(events)
    completed = Path(batch["requests"][0]["output"]).read_bytes()
    if cancel:
        def interrupted(fd):
            raise KeyboardInterrupt
        monkeypatch.setattr(worker.os, "fsync", interrupted)
        expected = KeyboardInterrupt
    else:
        entries = batch["requests"]
        Path(entries[1]["request"]["audio"]["path"]).write_bytes(b"changed after capture")
        expected = AlignmentError
    with pytest.raises(expected) as error:
        next(events)
    assert error.value.batch_key == "window-1"
    assert first["key"] == "window-0"
    assert Path(batch["requests"][0]["output"]).read_bytes() == completed
    assert not Path(batch["requests"][1]["output"]+".partial").exists()


def test_batch_cli_jsonl_and_keyed_error(tmp_path, monkeypatch, capsys):
    import alignment.worker as worker
    batch = batch_inputs(tmp_path)
    batch_path = tmp_path/"batch.json"
    batch_path.write_text(json.dumps(batch))
    actual = worker.process_batch
    monkeypatch.setattr(worker, "process_batch",
        lambda b, **kwargs: actual(b, PersistentFake, **kwargs))
    monkeypatch.setattr("sys.argv", ["worker", "--batch-request", str(batch_path)])
    assert worker.main() == 0
    capture = capsys.readouterr()
    assert [json.loads(line)["key"] for line in capture.out.splitlines()] == ["window-0", "window-1"]
    assert capture.err == ""
    Path(batch["requests"][1]["request"]["audio"]["path"]).write_bytes(b"changed after capture")
    assert worker.main() == 1
    capture = capsys.readouterr()
    assert len(capture.out.splitlines()) == 1
    assert json.loads(capture.err)["key"] == "window-1"


def test_real_backend_resets_only_audio_state_not_models():
    backend = LocalBackend.__new__(LocalBackend)
    backend.window_count = 0
    backend.xlsr_resource = {}
    models = [object(), object(), object()]
    backend.model, backend.whisper, backend.xlsr_model = models
    for _ in range(2):
        backend.emissions = backend.xlsr_emissions = backend.whisper_encoded = object()
        backend.waveform = object()
        backend.greedy = backend.xlsr_greedy = [object()]
        backend._reset_window()
        assert backend.emissions is backend.xlsr_emissions is backend.whisper_encoded is None
        assert backend.waveform is None and backend.greedy == backend.xlsr_greedy == []
        assert [backend.model, backend.whisper, backend.xlsr_model] == models
        assert backend.metrics["xlsr_encoder_calls"] == backend.metrics["whisper_encoder_calls"] == 0
        assert backend.metrics["mms_model_load_calls"] == int(backend.window_count == 1)


def test_batch_unowned_partial_survives(tmp_path):
    batch = batch_inputs(tmp_path)
    partial = Path(batch["requests"][1]["output"]+".partial")
    partial.write_text("not owned by this worker")
    events = process_batch(batch, PersistentFake)
    next(events)
    with pytest.raises(FileExistsError) as error:
        next(events)
    assert error.value.batch_key == "window-1"
    assert partial.read_text() == "not owned by this worker"
    assert Path(batch["requests"][0]["output"]).is_file()


@pytest.mark.parametrize("arguments", [
    ["--request", "/r", "--batch-request", "/b", "--resources", "/s"],
    ["--batch-request", "/b", "--resources", "/s", "--output", "/o"],
    ["--batch-request", "/b", "--resources", "/s"],
    ["--request", "/r", "--output", "/o"],
    ["--request", "/r", "--resources", "/s"],
    ["--request", "/r", "--resources", "/s", "--output", "/o", "--progress-events"],
])
def test_batch_cli_modes_are_exclusive(arguments, monkeypatch):
    from alignment.worker import main
    monkeypatch.setattr("sys.argv", ["worker", *arguments])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_batch_cli_cancel_reports_key_and_preserves_completion(tmp_path, monkeypatch, capsys):
    import alignment.worker as worker
    batch = batch_inputs(tmp_path)
    actual = worker.process_batch

    def invoke(b, **kwargs):
        events = actual(b, PersistentFake, **kwargs)
        yield next(events)
        def interrupted(fd):
            raise KeyboardInterrupt
        monkeypatch.setattr(worker.os, "fsync", interrupted)
        yield next(events)

    batch_path = tmp_path/"batch.json"
    batch_path.write_text(json.dumps(batch))
    monkeypatch.setattr(worker, "process_batch", invoke)
    monkeypatch.setattr("sys.argv", ["worker", "--batch-request", str(batch_path)])
    assert worker.main() == 130
    capture = capsys.readouterr()
    assert json.loads(capture.out)["key"] == "window-0"
    assert json.loads(capture.err) == {"error": "alignment_cancelled", "key": "window-1"}
    assert not Path(batch["requests"][1]["output"]+".partial").exists()


def test_warm_whisper_model_reencodes_each_distinct_window(monkeypatch):
    import sys
    from types import SimpleNamespace
    import numpy as np

    class Features:
        nb_max_frames = 3000
        def __call__(self, waveform):
            return np.array([[len(waveform)]])

    class Model:
        hf_tokenizer = None
        model = SimpleNamespace(is_multilingual=False)
        max_length = 448
        feature_extractor = Features()
        encoded = []
        def encode(self, features):
            self.encoded.append(int(features[0, 0]))
            return int(features[0, 0])
        def find_alignment(self, tokenizer, tokens, encoded, frames):
            assert encoded == self.encoded[-1]
            return [[{"word": "ein", "tokens": [1], "start": 0.1, "end": 0.2}]]
        def add_word_timestamps(self, segments, *args):
            segments[0][0]["words"] = [{"word": "ein", "start": 0.1, "end": 0.2}]

    class Tokenizer:
        sot_sequence = [0]
        def __init__(self, *args, **kwargs):
            pass
        def encode(self, text):
            assert text == " ein"
            return [1]

    def unexpected_model_load(*args, **kwargs):
        raise AssertionError("warm model must not load again")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=unexpected_model_load))
    monkeypatch.setitem(sys.modules, "faster_whisper.tokenizer", SimpleNamespace(Tokenizer=Tokenizer))
    monkeypatch.setattr("alignment.backends.memory_guard", lambda minimum: None)
    backend = LocalBackend.__new__(LocalBackend)
    backend.limits = {"min_available_bytes": 4*1024**3}
    backend.window_count = 0
    backend.xlsr_resource = None
    backend.xlsr_model = None
    backend.whisper_resource = {}
    backend.whisper = Model()
    for length in (32000, 48000):
        backend._reset_window()
        backend.waveform = np.zeros(length, dtype=np.float32)
        backend.dtw("ein", "de")
        assert backend.metrics["whisper_encoder_calls"] == 1
        assert backend.metrics["whisper_model_load_calls"] == 0
    assert backend.whisper.encoded == [32000, 48000]


def test_inline_batch_preserves_standalone_semantic_results_and_publication(tmp_path):
    batch = batch_inputs(tmp_path)
    expected = []
    for index, entry in enumerate(batch["requests"]):
        destination = tmp_path/f"standalone-{index}.json"
        atomic_write(destination, run(entry["request"], batch["resources"], PersistentFake))
        expected.append(destination.read_bytes())
    events = list(process_batch(batch, PersistentFake))
    assert [Path(entry["output"]).read_bytes() for entry in batch["requests"]] == expected
    assert [event["key"] for event in events] == ["window-0", "window-1"]
    assert [event["output_sha256"] for event in events] == [
        digest(Path(entry["output"])) for entry in batch["requests"]]


@pytest.mark.parametrize("failure", ["legacy_batch", "boolean_batch", "missing_resources",
    "legacy_resource", "boolean_resource", "external_request", "legacy_request", "empty", "extra"])
def test_inline_batch_schema_preflight_never_loads_models(tmp_path, failure):
    batch = batch_inputs(tmp_path)
    if failure == "legacy_batch":
        batch["schema_version"] = 1
    elif failure == "boolean_batch":
        batch["schema_version"] = True
    elif failure == "missing_resources":
        batch.pop("resources")
    elif failure == "legacy_resource":
        batch["resources"]["schema_version"] = 2
    elif failure == "boolean_resource":
        batch["resources"]["schema_version"] = True
    elif failure == "external_request":
        batch["requests"][0]["request"] = str(tmp_path/"old.request.json")
    elif failure == "legacy_request":
        batch["requests"][0]["request"]["schema_version"] = 2
    elif failure == "empty":
        batch["requests"] = []
    else:
        batch["resources_path"] = str(tmp_path/"resources.json")
    PersistentFake.loads = 0
    with pytest.raises(AlignmentError):
        list(process_batch(batch, PersistentFake))
    assert PersistentFake.loads == 0
    assert not any(Path(entry["output"]).exists() for entry in batch["requests"])


@pytest.mark.parametrize("input_kind", ["weight", "model_manifest", "model_directory", "tdt_manifest", "batch"])
def test_inline_batch_outputs_cannot_overwrite_captured_inputs(tmp_path, input_kind):
    batch = batch_inputs(tmp_path)
    protected = tmp_path/f"{input_kind}.json"
    protected.write_text("original input")
    kwargs = {}
    if input_kind == "weight":
        batch["resources"]["mms"] = {"path": str(protected)}
    elif input_kind == "model_manifest":
        batch["resources"]["mms"] = {"manifest": {"path": str(protected)}}
    elif input_kind == "model_directory":
        batch["resources"]["xlsr"] = {"directory": str(tmp_path), "files": {protected.name: "a"*64}}
    elif input_kind == "tdt_manifest":
        batch["requests"][0]["request"]["tdt"] = {"model_manifest": {"path": str(protected)}}
    else:
        kwargs["protected_paths"] = (protected,)
    batch["requests"][1]["output"] = str(protected)
    PersistentFake.loads = 0
    with pytest.raises(AlignmentError, match="overwrite") as error:
        list(process_batch(batch, PersistentFake, **kwargs))
    assert error.value.batch_key == "window-1"
    assert PersistentFake.loads == 0
    assert protected.read_text() == "original input"


@pytest.mark.parametrize("mutated", ["audio", "tdt", "model_manifest", "source"])
def test_inline_batch_checks_input_mutations_at_each_window(tmp_path, mutated):
    batch = batch_inputs(tmp_path)
    request = batch["requests"][1]["request"]
    manifest, companion = tmp_path/"tdt-model.json", tmp_path/"tdt.json"
    manifest.write_text("{}")
    data = metadata(request)
    data["audio"]["duration_seconds"] = 3
    data["coordinates"]["window_end"] = 3
    data["model"] = {"repo": "opaque", "revision": "pinned",
                     "artifact_manifest_sha256": digest(manifest)}
    companion.write_text(json.dumps(data))
    request["tdt"] = {"path": str(companion), "sha256": digest(companion),
        "source_text": "ein", "source_id": "same-source",
        "model_manifest": {"path": str(manifest), "sha256": digest(manifest)}}
    list(process_batch(batch, PersistentFake))
    previous = [Path(entry["output"]).read_bytes() for entry in batch["requests"]]
    iterator = process_batch(batch, PersistentFake)
    assert next(iterator)["key"] == "window-0"
    if mutated == "audio":
        Path(request["audio"]["path"]).write_bytes(b"changed captured audio")
    elif mutated == "tdt":
        companion.write_text("changed captured companion")
    elif mutated == "model_manifest":
        manifest.write_text("changed captured manifest")
    else:
        request["sources"][0]["text"] = "changed without updating the content hash"
    with pytest.raises(AlignmentError) as error:
        next(iterator)
    assert error.value.batch_key == "window-1"
    assert [Path(entry["output"]).read_bytes() for entry in batch["requests"]] == previous


def test_batch_cli_uses_captured_resources_after_original_file_disappears(tmp_path, monkeypatch, capsys):
    import alignment.worker as worker
    batch = batch_inputs(tmp_path)
    original = tmp_path/"resources.json"
    original.write_text(json.dumps({**RESOURCES, "mms": {"sha256": "captured"}}))
    batch["resources"] = json.loads(original.read_text())
    batch_path = tmp_path/"batch.json"
    batch_path.write_text(json.dumps(batch))
    original.unlink()
    actual = worker.process_batch
    monkeypatch.setattr(worker, "process_batch",
        lambda captured, **kwargs: actual(captured, PersistentFake, **kwargs))
    monkeypatch.setattr("sys.argv", ["worker", "--batch-request", str(batch_path)])
    assert worker.main() == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert [json.loads(line)["key"] for line in captured.out.splitlines()] == ["window-0", "window-1"]
    for entry in batch["requests"]:
        output = json.loads(Path(entry["output"]).read_text())
        assert output["model_provenance"]["mms"] == {"sha256": "captured"}
