"""Small offline contract tests; no ONNX model or runtime is loaded."""
import hashlib
import contextlib
import importlib.util
import io
import json
import os
import sys
import types
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import primeline_onnx_worker as worker


@pytest.fixture(scope="module")
def exact_predecessor():
    value = os.environ.get("SHUM_PRIMELINE_PREDECESSOR_WORKER")
    if not value:
        pytest.skip("set SHUM_PRIMELINE_PREDECESSOR_WORKER for exact installed-byte differential")
    path = Path(value)
    assert path.is_absolute() and path.is_file() and not path.is_symlink()
    assert worker.sha256(path) == "b79921833792dc8114d9fb7285851125892e01c42211582b453c0976bbbd9eb5"
    helper = Path(worker.common.__file__)
    assert worker.sha256(path.parent/"main.py") == worker.sha256(helper)
    spec = importlib.util.spec_from_file_location("_shum_exact_primeline_predecessor", path)
    assert spec is not None and spec.loader is not None
    predecessor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predecessor)
    assert predecessor.common is worker.common
    assert predecessor.CONFIG == worker.CONFIG
    assert predecessor.SOURCE_REPO == worker.SOURCE_REPO
    assert predecessor.SOURCE_REVISION == worker.SOURCE_REVISION
    return predecessor


@pytest.mark.parametrize("mode", ["single", "serve"])
@pytest.mark.parametrize("case", [
    "unicode", "empty", "phrase", "fractional_duration", "ignored_bad_anchors",
    "invalid_text", "decode_error", "invalid_pcm", "invalid_rate", "stereo", "missing_clip",
])
def test_exact_predecessor_default_execution_differential(tmp_path, exact_predecessor, mode, case):
    _, _, clip, args = fixture(tmp_path)
    frames, rate, channels, width = 16000, 16000, 1, 2
    if case == "fractional_duration":
        frames = 38000
    elif case == "invalid_rate":
        rate = 8000
    elif case == "stereo":
        channels = 2
    elif case == "invalid_pcm":
        width = 1
    with wave.open(str(clip), "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0"*(frames*channels*width))
    if case == "missing_clip":
        clip.unlink()
    text = ("Grüezi, Привет! Straße — 你好.\n" if case == "unicode" else
            "" if case == "empty" else None if case == "invalid_text" else
            " ".join(["eine längere unveränderte Phrase"]*8) if case == "phrase" else "Hallo Welt")

    def execute(implementation, label):
        output = tmp_path/f"{label}.json"
        stdout, stderr = io.StringIO(), io.StringIO()
        loads = []

        class SyntheticDecoder:
            calls = 0
            def recognize(self, path):
                self.calls += 1
                print("synthetic decoder diagnostic")
                if case == "decode_error":
                    raise RuntimeError("synthetic decoder failure")
                return types.SimpleNamespace(text=text, tokens=[object()],
                                             timestamps=[float("nan"), -1, "invalid"])

        model = SyntheticDecoder()
        def factory(directory, threads):
            loads.append((str(directory), threads))
            return model

        cli = args + (["--serve"] if mode == "serve" else ["--input", str(clip), "--output", str(output)])
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = implementation.run(cli, factory=factory,
                stdin=io.StringIO(json.dumps({"input": str(clip)})+"\n"), stdout=stdout)
        assert not Path(str(output)+".alignment.json").exists()
        return {"code": code, "canonical_bytes": output.read_bytes() if output.exists() else None,
                "stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
                "calls": model.calls, "loads": loads}

    previous = execute(exact_predecessor, "previous")
    current = execute(worker, "current")
    assert current == previous
    rejected_clip = case in ("invalid_pcm", "invalid_rate", "stereo", "missing_clip")
    assert current["calls"] == (0 if rejected_clip else 1)
    assert current["code"] == (1 if rejected_clip or case in ("invalid_text", "decode_error") else 0)
    if mode == "single":
        assert current["stdout"] == ""
        encoded = current["canonical_bytes"]
    else:
        assert current["canonical_bytes"] is None
        assert len(current["stdout"].splitlines()) == 1
        encoded = current["stdout"]
    if current["code"] == 0:
        assert json.loads(encoded) == {"text": text, "language": None, "segments": [
            {"start": 0.0, "end": frames/rate, "text": text}] if text else []}


@pytest.mark.parametrize("mode", ["single", "serve"])
def test_exact_predecessor_default_cancellation_differential(tmp_path, exact_predecessor, mode):
    _, _, clip, args = fixture(tmp_path)
    observed = []
    for implementation, name in ((exact_predecessor, "previous"), (worker, "current")):
        output = tmp_path/f"{name}.json"
        stdout, stderr = io.StringIO(), io.StringIO()
        class Cancelled:
            calls = 0
            def recognize(self, path):
                self.calls += 1
                raise KeyboardInterrupt
        model = Cancelled()
        cli = args + (["--serve"] if mode == "serve" else ["--input", str(clip), "--output", str(output)])
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), pytest.raises(KeyboardInterrupt):
            implementation.run(cli, factory=lambda *_: model,
                stdin=io.StringIO(json.dumps({"input": str(clip)})+"\n"), stdout=stdout)
        assert not output.exists() and not Path(str(output)+".alignment.json").exists()
        observed.append((stdout.getvalue(), stderr.getvalue(), model.calls))
    assert observed[0] == observed[1] == ("", "", 1)


def fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "checkpoint.nemo").write_bytes(b"source")
    (source / worker.SOURCE_MANIFEST).write_text(json.dumps({
        "repo": worker.SOURCE_REPO,
        "revision": worker.SOURCE_REVISION,
        "files": {"checkpoint.nemo": hashlib.sha256(b"source").hexdigest()},
    }))
    graphs = tmp_path / "graphs"
    graphs.mkdir()
    for name in ("encoder-model.onnx", "decoder_joint-model.onnx", "vocab.txt"):
        (graphs / name).write_bytes(name.encode())
    (graphs / "config.json").write_text(json.dumps(worker.CONFIG))
    audit = {
        "source_sha256": hashlib.sha256(b"source").hexdigest(),
        "checkpoint_float_dtypes": {"torch.float32": 701},
        "onnx_initializer_dtypes": {
            "encoder-model.onnx": {"FLOAT": 612},
            "decoder_joint-model.onnx": {"FLOAT": 13},
        },
        "files": {p.name: p.stat().st_size for p in graphs.iterdir()},
    }
    (graphs / "export-check.json").write_text(json.dumps(audit))
    (graphs / worker.MANIFEST).write_text(
        json.dumps(worker.create_manifest(source / "checkpoint.nemo", graphs))
    )
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0" * 32000)
    args = ["--engine", "nemo", "--model", str(source), "--onnx-model", str(graphs), "--threads", "6"]
    return source, graphs, clip, args


class Decoder:
    calls = 0

    def recognize(self, path):
        self.calls += 1
        return type("Result", (), {"text": "Hallo Welt", "timestamps": [0.1, 0.4]})()


def test_single_clip_preserves_measured_coarse_timing(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "result.json"
    model = Decoder()
    assert worker.run(args + ["--input", str(clip), "--output", str(output)],
                      factory=lambda directory, threads: model) == 0
    assert json.loads(output.read_text()) == {
        "text": "Hallo Welt", "language": None,
        "segments": [{"start": 0.0, "end": 1.0, "text": "Hallo Welt"}],
    }
    assert model.calls == 1
    assert not Path(str(output) + ".alignment.json").exists()


def test_serve_loads_once_and_indexes_errors(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    loads = []
    model = Decoder()

    def factory(directory, threads):
        loads.append((directory, threads))
        return model

    stdout = io.StringIO()
    requests = io.StringIO(json.dumps({"input": str(clip)}) + "\n" +
                           json.dumps({"input": str(clip)}) + "\n" + '{"input":false}\n')
    assert worker.run(args + ["--serve"], factory=factory, stdin=requests, stdout=stdout) == 1
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert len(loads) == 1 and loads[0][1] == 6
    assert [row["text"] for row in lines[:2]] == ["Hallo Welt", "Hallo Welt"]
    assert lines[2]["error"].startswith("request[2]:")
    assert model.calls == 2


def test_rejects_changed_source_and_artifact(tmp_path):
    source, graphs, clip, args = fixture(tmp_path)
    cli = args + ["--input", str(clip), "--output", str(tmp_path / "out.json")]
    (graphs / "vocab.txt").write_bytes(b"x" * (graphs / "vocab.txt").stat().st_size)
    assert worker.run(cli, factory=lambda *_: Decoder()) == 1
    (graphs / "vocab.txt").write_bytes(b"vocab.txt")
    (source / "checkpoint.nemo").write_bytes(b"other!")
    assert worker.run(cli, factory=lambda *_: Decoder()) == 1
    assert not (tmp_path / "out.json").exists()


def test_model_relative_pointer_and_manifest_command(tmp_path):
    source, graphs, clip, args = fixture(tmp_path)
    (source.parent / worker.MANIFEST).write_text(json.dumps({"artifact_dir": "../graphs"}))
    cli = [arg for i, arg in enumerate(args) if i not in (4, 5)]
    assert worker.run(cli + ["--serve"], factory=lambda *_: Decoder(),
                      stdin=io.StringIO(json.dumps({"input": str(clip)}) + "\n"),
                      stdout=io.StringIO()) == 1
    (source.parent / worker.MANIFEST).write_text(json.dumps({"artifact_dir": str(graphs)}))
    output = io.StringIO()
    assert worker.run(args + ["--print-manifest"], stdout=output) == 0
    assert json.loads(output.getvalue())["artifact_sha256"]
    response = io.StringIO()
    assert worker.run(cli + ["--serve"], factory=lambda *_: Decoder(),
                      stdin=io.StringIO(json.dumps({"input": str(clip)}) + "\n"),
                      stdout=response) == 0
    assert json.loads(response.getvalue())["text"] == "Hallo Welt"


def test_invalid_pcm_and_decode_failure_are_indexed(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    with wave.open(str(clip), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(16000)
        wav.writeframes(b"\0" * 16000)
    output = io.StringIO()
    assert worker.run(args + ["--serve"], factory=lambda *_: Decoder(),
                      stdin=io.StringIO(json.dumps({"input": str(clip)}) + "\n"),
                      stdout=output) == 1
    assert "request[0]" in json.loads(output.getvalue())["error"]
    with wave.open(str(clip), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\0" * 32000)

    class Broken:
        def recognize(self, path):
            raise RuntimeError("decoder crashed")

    output = io.StringIO()
    assert worker.run(args + ["--serve"], factory=lambda *_: Broken(),
                      stdin=io.StringIO(json.dumps({"input": str(clip)}) + "\n"),
                      stdout=output) == 1
    assert "decoder crashed" in json.loads(output.getvalue())["error"]


def test_runtime_uses_cpu_tdt_and_six_threads(tmp_path, monkeypatch):
    _, graphs, _, _ = fixture(tmp_path)
    seen = {}

    class SessionOptions:
        pass

    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class Model:
        asr = types.SimpleNamespace(_encoder=Session(), _decoder_joint=Session())

        def with_timestamps(self):
            seen["timestamps"] = True
            return self

    def load_model(kind, **kwargs):
        seen.update(kind=kind, **kwargs)
        return Model()

    monkeypatch.setitem(sys.modules, "onnx_asr", types.SimpleNamespace(load_model=load_model))
    monkeypatch.setitem(sys.modules, "onnxruntime",
                        types.SimpleNamespace(SessionOptions=SessionOptions))
    worker.load_model(graphs, 6)
    assert seen["kind"] == "nemo-conformer-tdt"
    assert seen["path"] == graphs
    assert seen["providers"] == ["CPUExecutionProvider"]
    assert seen["sess_options"].intra_op_num_threads == 6
    assert seen["sess_options"].inter_op_num_threads == 1
    assert seen["timestamps"]


def test_missing_provenance_fails_before_runtime_load(tmp_path):
    _, graphs, clip, args = fixture(tmp_path)
    (graphs / worker.MANIFEST).unlink()
    loaded = []
    output = io.StringIO()
    assert worker.run(args + ["--serve"], factory=lambda *_: loaded.append(True),
                      stdin=io.StringIO(json.dumps({"input": str(clip)}) + "\n"),
                      stdout=output) == 1
    assert not loaded
    assert "provenance" in json.loads(output.getvalue())["error"]


def test_rejects_wrong_rust_manifest_schema_and_revision(tmp_path):
    source, graphs, _, _ = fixture(tmp_path)
    checkpoint = source / "checkpoint.nemo"
    source_manifest = source / worker.SOURCE_MANIFEST
    invalid = {"repo": worker.SOURCE_REPO, "revision": worker.SOURCE_REVISION,
               "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    source_manifest.write_text(json.dumps(invalid))
    try:
        worker.create_manifest(checkpoint, graphs)
    except worker.common.AdapterError as exc:
        assert "schema" in str(exc)
    else:
        assert False, "missing Rust files map accepted"
    invalid["files"] = {"checkpoint.nemo": invalid.pop("sha256")}
    invalid["revision"] = "wrong-revision"
    source_manifest.write_text(json.dumps(invalid))
    try:
        worker.create_manifest(checkpoint, graphs)
    except worker.common.AdapterError as exc:
        assert "revision" in str(exc)
    else:
        assert False, "wrong source revision accepted"


class TimestampedDecoder:
    def __init__(self, text="Grüezi, Привет!", tokens=None, timestamps=None):
        self.calls = 0
        self.result = types.SimpleNamespace(
            text=text,
            tokens=["Grü", "ezi", ", ", "При", "вет", "!"] if tokens is None else tokens,
            timestamps=[0.0, 0.1, 0.2, 0.2, 0.5, 1.0] if timestamps is None else timestamps,
        )

    def recognize(self, path):
        self.calls += 1
        print("decoder diagnostic")
        return self.result


def test_alignment_sidecar_is_opt_in_atomic_and_text_preserving(tmp_path, monkeypatch, capsys):
    _, graphs, clip, args = fixture(tmp_path)
    baseline = tmp_path / "baseline.json"
    first = TimestampedDecoder()
    assert worker.run(args + ["--input", str(clip), "--output", str(baseline)],
                      factory=lambda *_: first) == 0
    output = tmp_path / ".result.part.json"
    sidecar = Path(str(output) + ".alignment.json")
    observed = []
    replace = worker.os.replace

    def record(source, target):
        if Path(target) == sidecar:
            observed.append(Path(source))
            assert sidecar != Path(source)
            assert json.loads(Path(source).read_text())["schema_version"] == 1
        return replace(source, target)

    monkeypatch.setattr(worker.os, "replace", record)
    model = TimestampedDecoder()
    assert worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                      factory=lambda *_: model) == 0
    assert first.calls == model.calls == 1
    assert output.read_bytes() == baseline.read_bytes()
    assert observed == [Path(str(sidecar) + ".partial")]
    assert not observed[0].exists()
    metadata = json.loads(sidecar.read_text())
    assert metadata["kind"] == "tdt_token_emission_anchors"
    assert metadata["audio"] == {"sha256": worker.sha256(clip), "sample_rate": 16000,
                                 "duration_seconds": 1.0}
    assert metadata["model"]["repo"] == worker.SOURCE_REPO
    assert metadata["model"]["revision"] == worker.SOURCE_REVISION
    assert metadata["model"]["artifact_manifest_sha256"] == worker.sha256(graphs / worker.MANIFEST)
    assert metadata["coordinates"] == {
        "unit": "seconds", "origin": "input_wav_start",
        "window_start": 0.0, "window_end": 1.0, "global_offset": None,
    }
    text = json.loads(output.read_text())["text"]
    assert metadata["source_text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert metadata["token_text_mapping"] == {"status": "exact", "reason": None, "range_unit": "utf8_bytes",
                                               "method": "original_subword_concatenation"}
    assert "".join(entry["token"] for entry in metadata["tokens"]) == text
    for entry in metadata["tokens"]:
        start, end = entry["text_byte_range"]
        assert text.encode()[start:end].decode() == entry["token"]
        assert set(entry) == {"token", "emission_seconds", "text_byte_range"}
    assert capsys.readouterr().out == ""


def test_alignment_mapping_mismatch_is_explicit_not_guessed(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "result.json"
    model = TimestampedDecoder(text="Hallo", tokens=["XXHallo"], timestamps=[0.3])
    assert worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                      factory=lambda *_: model) == 0
    metadata = json.loads(Path(str(output) + ".alignment.json").read_text())
    assert metadata["token_text_mapping"]["status"] == "unsupported"
    assert metadata["token_text_mapping"]["reason"] == "original_subword_concatenation_differs_from_recognized_text"
    assert metadata["tokens"] == [{"token": "XXHallo", "emission_seconds": 0.3, "text_byte_range": None}]
    assert json.loads(output.read_text())["text"] == "Hallo"
    assert model.calls == 1


@pytest.mark.parametrize("tokens,timestamps", [
    (["Hallo"], [float("nan")]), (["Hallo"], [float("inf")]),
    (["Hallo"], [-0.01]), (["Hallo"], [1.001]), (["Hallo"], [True]),
    (["Hallo"], ["0.1"]), (["Hal", "lo"], [0.5, 0.4]),
    (["Hallo"], []), ([], []), ([""], [0.0]), ([42], [0.0]),
])
def test_requested_invalid_alignment_fails_without_result(tmp_path, tokens, timestamps, capsys):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"
    model = TimestampedDecoder(text="Hallo", tokens=tokens, timestamps=timestamps)
    assert worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                      factory=lambda *_: model) == 1
    assert model.calls == 1
    assert not output.exists()
    assert not Path(str(output) + ".alignment.json").exists()
    assert "alignment" in capsys.readouterr().err


def test_default_does_not_read_audio_for_metadata_or_validate_anchors(tmp_path, monkeypatch):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"
    original = worker.sha256

    def no_audio_hash(path):
        assert path != clip
        return original(path)

    monkeypatch.setattr(worker, "sha256", no_audio_hash)
    model = TimestampedDecoder(timestamps=[float("nan")])
    assert worker.run(args + ["--input", str(clip), "--output", str(output)],
                      factory=lambda *_: model) == 0
    assert model.calls == 1
    assert not Path(str(output) + ".alignment.json").exists()


def test_empty_recognition_has_empty_exact_metadata(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"
    model = TimestampedDecoder(text="", tokens=[], timestamps=[])
    assert worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                      factory=lambda *_: model) == 0
    assert json.loads(output.read_text())["segments"] == []
    metadata = json.loads(Path(str(output) + ".alignment.json").read_text())
    assert metadata["tokens"] == []
    assert metadata["token_text_mapping"]["status"] == "exact"


def test_serve_companion_keeps_stdout_schema_and_recognizes_once(tmp_path, capsys):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "request.json"
    stdout = io.StringIO()
    model = TimestampedDecoder()
    request = io.StringIO(json.dumps({"input": str(clip), "output": str(output)}) + "\n")
    assert worker.run(args + ["--serve", "--alignment-metadata"], factory=lambda *_: model,
                      stdin=request, stdout=stdout) == 0
    assert model.calls == 1
    response = json.loads(stdout.getvalue())
    assert set(response) == {"text", "language", "segments"}
    assert response["text"] == model.result.text
    assert Path(str(output) + ".alignment.json").is_file()
    assert not output.exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("output", [None, False, "relative.json"])
def test_serve_requested_metadata_requires_absolute_output(tmp_path, output):
    _, _, clip, args = fixture(tmp_path)
    request = {"input": str(clip), "output": output}
    stdout = io.StringIO()
    model = TimestampedDecoder()
    assert worker.run(args + ["--serve", "--alignment-metadata"], factory=lambda *_: model,
                      stdin=io.StringIO(json.dumps(request) + "\n"), stdout=stdout) == 1
    assert model.calls == 0
    assert json.loads(stdout.getvalue())["error"].startswith("request[0]:")


def test_serve_invalid_metadata_is_indexed_not_success(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"
    model = TimestampedDecoder(tokens=["Hallo"], timestamps=[2.0])
    stdout = io.StringIO()
    assert worker.run(args + ["--serve", "--alignment-metadata"], factory=lambda *_: model,
                      stdin=io.StringIO(json.dumps({"input": str(clip), "output": str(output)}) + "\n"),
                      stdout=stdout) == 1
    assert model.calls == 1
    assert "alignment timestamp[0]" in json.loads(stdout.getvalue())["error"]
    assert not Path(str(output) + ".alignment.json").exists()


@pytest.mark.parametrize("cancel", [False, True])
def test_atomic_metadata_publication_failure_preserves_existing(tmp_path, monkeypatch, cancel):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"
    sidecar = Path(str(output) + ".alignment.json")
    sidecar.write_text("previous companion")
    replace = worker.os.replace

    def fail(source, target):
        if Path(target) == sidecar:
            if cancel:
                raise KeyboardInterrupt
            raise OSError("publication failed")
        return replace(source, target)

    monkeypatch.setattr(worker.os, "replace", fail)
    model = TimestampedDecoder()
    cli = args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"]
    if cancel:
        with pytest.raises(KeyboardInterrupt):
            worker.run(cli, factory=lambda *_: model)
    else:
        assert worker.run(cli, factory=lambda *_: model) == 1
    assert model.calls == 1
    assert sidecar.read_text() == "previous companion"
    assert not Path(str(sidecar) + ".partial").exists()
    assert not output.exists()


def test_existing_partial_is_not_overwritten_or_removed(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"
    partial = Path(str(output) + ".alignment.json.partial")
    partial.write_text("not owned by this call")
    assert worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                      factory=lambda *_: TimestampedDecoder()) == 1
    assert partial.read_text() == "not owned by this call"
    assert not output.exists()


def test_recognition_cancellation_keeps_existing_behavior(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"

    class Cancelled:
        def recognize(self, path):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                   factory=lambda *_: Cancelled())
    assert not output.exists()
    assert not Path(str(output) + ".alignment.json").exists()


def test_changed_audio_cannot_produce_successful_metadata(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"

    class Changed(TimestampedDecoder):
        def recognize(self, path):
            result = super().recognize(path)
            path.write_bytes(b"changed")
            return result

    assert worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                      factory=lambda *_: Changed()) == 1
    assert not output.exists()
    assert not Path(str(output) + ".alignment.json").exists()


def test_requested_missing_decoder_tokens_fails_explicitly(tmp_path, capsys):
    _, _, clip, args = fixture(tmp_path)
    output = tmp_path / "out.json"
    model = Decoder()
    assert worker.run(args + ["--input", str(clip), "--output", str(output), "--alignment-metadata"],
                      factory=lambda *_: model) == 1
    assert model.calls == 1
    assert "token and timestamp sequences" in capsys.readouterr().err
    assert not output.exists()


def test_manifest_mode_cannot_request_alignment_metadata(tmp_path):
    _, _, _, args = fixture(tmp_path)
    with pytest.raises(SystemExit) as exc:
        worker.parse_args(args + ["--print-manifest", "--alignment-metadata"])
    assert exc.value.code == 2


def test_local_attention_required_rejects_legacy_before_loading(tmp_path):
    _, _, clip, args = fixture(tmp_path)
    loaded = []
    output = io.StringIO()
    assert worker.run(args + ["--serve", "--require-local-attention"], factory=lambda *_: loaded.append(True),
                      stdin=io.StringIO(json.dumps({"input": str(clip)}) + "\n"), stdout=output) == 1
    assert not loaded
    assert "requires the verified" in json.loads(output.getvalue())["error"]


def local_fixture(tmp_path, monkeypatch):
    source, graphs, clip, args = fixture(tmp_path)
    digest = worker.sha256(source / "checkpoint.nemo")
    monkeypatch.setattr(worker, "SOURCE_SHA256", digest)
    (graphs / "frontend-model.onnx").write_bytes(b"frontend")
    audit = json.loads((graphs / "export-check.json").read_text())
    audit.update(attention=worker.LOCAL_ATTENTION, frontend=worker.LOCAL_FRONTEND,
                 runtime=worker.LOCAL_RUNTIME, license=worker.LOCAL_LICENSE,
                 runtime_verification={"passed": True},
                 export_settings={"checkpoint_weights_unchanged": True, "opset": 17, "dtype": "float32",
                                  "source_attention_use_bias": False, "local_projection_use_bias": False})
    audit["onnx_initializer_dtypes"]["frontend-model.onnx"] = {"FLOAT": 5}
    audit["files"]["frontend-model.onnx"] = len(b"frontend")
    (graphs / "export-check.json").write_text(json.dumps(audit))
    (graphs / worker.MANIFEST).write_text(json.dumps(worker.create_manifest(source / "checkpoint.nemo", graphs)))
    return source, graphs, clip, args


def test_local_manifest_binds_attention_frontend_runtime_and_graph(tmp_path, monkeypatch):
    source, graphs, _, _ = local_fixture(tmp_path, monkeypatch)
    manifest_path = graphs / worker.MANIFEST
    manifest = json.loads(manifest_path.read_text())
    assert manifest["version"] == 2
    assert manifest["attention"]["context_size"] == [256, 256]
    worker.verify_artifacts(source / "checkpoint.nemo", graphs)
    manifest["attention"]["context_size"] = [128, 128]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(worker.common.AdapterError, match="capability mismatch"):
        worker.verify_artifacts(source / "checkpoint.nemo", graphs)


def test_local_whole_source_is_not_duration_limited_or_copied(tmp_path, monkeypatch):
    _, _, clip, args = local_fixture(tmp_path, monkeypatch)
    with wave.open(str(clip), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0" * (401 * 16000 * 2))
    seen = []
    class FullSource:
        def recognize(self, path):
            seen.append(path)
            return types.SimpleNamespace(text="Hallo", tokens=[" Hallo"], timestamps=[399.0])
    output = tmp_path / "whole.json"
    assert worker.run(args + ["--alignment-metadata", "--input", str(clip),
                              "--output", str(output)], factory=lambda *_: FullSource()) == 0
    assert seen == [clip]
    result = json.loads(output.read_text())
    assert result["segments"] == [{"start": 0.0, "end": 401.0, "text": "Hallo"}]
    metadata = json.loads(Path(str(output) + ".alignment.json").read_text())
    assert metadata["audio"]["duration_seconds"] == 401.0
    assert metadata["tokens"][0]["emission_seconds"] == 399.0
    assert metadata["tokens"][0]["original_token"] == " Hallo"


def test_decoder_normalization_conserves_canonical_utf8_and_original_emissions():
    result = types.SimpleNamespace(text="Grüezi Welt!", tokens=[" ", "Grü", "ezi", "  Welt", "! "],
                                   timestamps=[0.0, 0.1, 0.2, 0.3, 0.4])
    value = worker.alignment_metadata(result, 1.0, "a" * 64, "b" * 64)
    assert value["token_text_mapping"]["status"] == "exact"
    assert "".join(x["token"] for x in value["tokens"]) == result.text
    assert len(value["tokens"]) + len(value["unmapped_emissions"]) == len(result.tokens)
    for entry in value["tokens"]:
        first, last = entry["text_byte_range"]
        assert result.text.encode()[first:last].decode() == entry["token"]
        assert entry["emission_seconds"] in result.timestamps
    assert value["unmapped_emissions"][0]["token"] == " "


@pytest.mark.parametrize("frames", [1, 769, 2048, 2049, 4801])
def test_bounded_frontend_has_exact_convolution_halos_and_final_frame_count(frames):
    np = pytest.importorskip("numpy")
    features = np.arange(frames, dtype=np.float32)[None, None, :]
    def conv(value):
        for _ in range(3):
            padded = np.pad(value, ((0, 0), (0, 0), (1, 1)))
            value = (padded[:, :, :-2:2] + padded[:, :, 1:-1:2] + padded[:, :, 2::2]) / 3
            value = np.maximum(value + 0.1, 0)
        return value
    expected = conv(features)
    calls = []
    class Frontend:
        def run(self, outputs, inputs):
            calls.append(inputs["audio_signal"].shape[-1])
            return conv(inputs["audio_signal"]), (inputs["length"] + 7) // 8
    class Encoder:
        def run(self, outputs, inputs):
            assert inputs["audio_signal"].shape[-1] == (frames + 7) // 8
            np.testing.assert_array_equal(inputs["audio_signal"], expected)
            return inputs["audio_signal"], inputs["length"]
    output, lengths = worker.bounded_frontend_encode(types.SimpleNamespace(_encoder=Encoder()), Frontend(),
                                                      features, np.array([frames], dtype=np.int64))
    assert output.shape == (1, (frames + 7) // 8, 1)
    assert lengths.tolist() == [(frames + 7) // 8]
    assert max(calls) <= 2048 + 16


def test_unverified_local_export_is_rejected_before_loading(tmp_path, monkeypatch):
    source, graphs, _, _ = local_fixture(tmp_path, monkeypatch)
    audit_path = graphs / "export-check.json"
    audit = json.loads(audit_path.read_text())
    audit.pop("runtime_verification")
    audit_path.write_text(json.dumps(audit))
    (graphs / worker.MANIFEST).write_text(json.dumps(worker.create_manifest(source / "checkpoint.nemo", graphs)))
    with pytest.raises(worker.common.AdapterError, match="runtime verification"):
        worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)


def layered_fixture(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    from primeline_local_features import FEATURE_GRAPH, FEATURES_PROFILE, SOURCE_GRAPH_SHA256
    source, graphs, clip, args = local_fixture(tmp_path, monkeypatch)
    audit = json.loads((graphs / "export-check.json").read_text())
    audit["attention"] = worker.LAYERED_ATTENTION
    audit["encoder_layers"] = worker.LOCAL_LAYERS
    for name in worker.LAYER_GRAPHS[:-1] + [FEATURE_GRAPH]:
        (graphs / name).write_bytes(name.encode())
        audit["onnx_initializer_dtypes"][name] = {"FLOAT": 1}
        audit["files"][name] = len(name.encode())
    audit["features"] = {"profile": FEATURES_PROFILE, "graph": FEATURE_GRAPH,
                         "graph_sha256": worker.sha256(graphs / FEATURE_GRAPH),
                         "source_graph_sha256": SOURCE_GRAPH_SHA256,
                         "runtime_module_sha256": worker.sha256(Path(worker.__file__).with_name("primeline_local_features.py"))}
    audit["export_settings"]["runtime_worker_sha256"] = worker.sha256(Path(worker.__file__))
    core = worker.LOCAL_LAYERS["core_encoder_frames"]
    audit["runtime_verification"].update(
        native_local_parity=[{"encoded_frames": frames, "length_exact": True}
                             for frames in (256, 257, 1025, core - 1, core, core + 1)],
        decoded_v2_parity=[{"duration_seconds": duration, "exact": dict.fromkeys(
            ("features_lens", "hidden_lens", "ids", "anchors", "text", "tokens", "timestamps"), True)} for duration in (25, 82)],
        reference_manifest_sha256="a" * 64)
    (graphs / "export-check.json").write_text(json.dumps(audit))
    (graphs / worker.MANIFEST).write_text(json.dumps(worker.create_manifest(source / "checkpoint.nemo", graphs)))
    return source, graphs, clip, args


def test_v2_remains_verifiable_but_cannot_request_bounded_memory(tmp_path, monkeypatch):
    source, graphs, _, _ = local_fixture(tmp_path, monkeypatch)
    worker.verify_artifacts(source / "checkpoint.nemo", graphs)
    with pytest.raises(worker.common.AdapterError, match="bounded-memory v3"):
        worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)


def test_v3_manifest_binds_every_layer_feature_graph_and_runtime(tmp_path, monkeypatch):
    source, graphs, _, _ = layered_fixture(tmp_path, monkeypatch)
    worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)
    (graphs / "encoder-layer-11.onnx").write_bytes(b"modified")
    with pytest.raises(worker.common.AdapterError, match="size mismatch"):
        worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)


@pytest.mark.parametrize("field", ["encoder_layers", "features", "runtime_worker_sha256", "decoded_v2_parity"])
def test_v3_rejects_unbound_geometry_code_or_decoder_evidence(tmp_path, monkeypatch, field):
    source, graphs, _, _ = layered_fixture(tmp_path, monkeypatch)
    audit_path = graphs / "export-check.json"
    audit = json.loads(audit_path.read_text())
    if field == "encoder_layers":
        audit[field] = {**audit[field], "halo_encoder_frames": [256, 256]}
    elif field == "features":
        audit[field] = {**audit[field], "runtime_module_sha256": "f" * 64}
    elif field == "runtime_worker_sha256":
        audit["export_settings"][field] = "f" * 64
    else:
        audit["runtime_verification"][field][0]["exact"]["anchors"] = False
    audit_path.write_text(json.dumps(audit))
    with pytest.raises(worker.common.AdapterError):
        if field == "decoded_v2_parity":
            (graphs / worker.MANIFEST).write_text(json.dumps(worker.create_manifest(source / "checkpoint.nemo", graphs)))
            worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)
        else:
            worker.create_manifest(source / "checkpoint.nemo", graphs)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_v3_fresh_export_rejects_missing_current_core_native_boundary(tmp_path, monkeypatch, offset):
    source, graphs, _, _ = layered_fixture(tmp_path, monkeypatch)
    audit_path = graphs / "export-check.json"
    audit = json.loads(audit_path.read_text())
    missing = worker.LOCAL_LAYERS["core_encoder_frames"] + offset
    verification = audit["runtime_verification"]
    verification["native_local_parity"] = [item for item in verification["native_local_parity"]
                                            if item["encoded_frames"] != missing]
    audit_path.write_text(json.dumps(audit))
    (graphs / worker.MANIFEST).write_text(json.dumps(worker.create_manifest(source / "checkpoint.nemo", graphs)))
    with pytest.raises(worker.common.AdapterError, match="native boundary"):
        worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)


@pytest.mark.parametrize("drift", [None, "core_boundary", "anchors", "utf8_mapping", "graph", "reference_worker", "timing"])
def test_coalescing_keeps_original_graphs_and_requires_exact_boundary_consumers(tmp_path, monkeypatch, drift):
    source, graphs, _, _ = layered_fixture(tmp_path, monkeypatch)
    audit_path = graphs / "export-check.json"
    audit = json.loads(audit_path.read_text())
    original_manifest = json.loads((graphs / worker.MANIFEST).read_text())
    original_audit = json.loads(audit_path.read_text())
    original_audit["encoder_layers"]["core_encoder_frames"] = 1024
    original_audit["export_settings"]["runtime_worker_sha256"] = "e" * 64
    original_audit["runtime_verification"]["native_local_parity"] = [
        item for item in original_audit["runtime_verification"]["native_local_parity"]
        if item["encoded_frames"] in (256, 257, 1025)]
    (graphs / "original-export-check.json").write_text(json.dumps(original_audit))
    original_manifest.update(encoder_layers=original_audit["encoder_layers"],
                             export_settings=original_audit["export_settings"],
                             profile_sha256=worker.profile_sha256(original_audit),
                             export_audit_sha256=worker.sha256(graphs / "original-export-check.json"))
    if drift == "graph":
        original_manifest["artifact_sha256"]["encoder-layer-11.onnx"] = "f" * 64
    (graphs / "original-primeline-manifest.json").write_text(json.dumps(original_manifest))
    reference_hash = worker.sha256(graphs / "original-primeline-manifest.json")
    core = worker.LOCAL_LAYERS["core_encoder_frames"]
    statistics = {"gain_fraction": 0.18, "counterbalanced_cycle_gains": [0.13, 0.20]}
    if drift == "timing":
        statistics["counterbalanced_cycle_gains"][1] = -0.01
    benchmark = {"statistics": {str(core): statistics}, "reference_manifest_sha256": reference_hash,
                 "runtime_worker_sha256": "e" * 64, "source_sha256": audit["source_sha256"]}
    (graphs / "core-coalescing-benchmark.json").write_text(json.dumps(benchmark))
    exact = dict.fromkeys(("features_lens", "hidden_lens", "ids", "anchors", "text", "tokens", "timestamps"), True)
    decoded = [{"encoded_frames": frames, "exact": exact.copy(), "companion_exact": True,
                "token_text_mapping": {"status": "exact"}} for frames in (core - 1, core, core + 1, core + 7)]
    if drift == "core_boundary":
        decoded = [item for item in decoded if item["encoded_frames"] != core + 1]
    elif drift == "anchors":
        decoded[0]["exact"]["anchors"] = False
    elif drift == "utf8_mapping":
        decoded[0]["token_text_mapping"]["status"] = "unsupported"
    proof = {"passed": True, "baseline_core_encoder_frames": 1024, "candidate_core_encoder_frames": core,
             "reference_manifest_sha256": reference_hash,
             "original_audit_sha256": worker.sha256(graphs / "original-export-check.json"),
             "reference_worker_sha256": "d" * 64 if drift == "reference_worker" else "e" * 64,
             "benchmark": statistics, "decoded_parity": decoded}
    audit["runtime_verification"]["encoder_core_coalescing"] = proof
    audit["runtime_verification"]["native_local_parity"] = original_audit["runtime_verification"]["native_local_parity"]
    for name in ("original-export-check.json", "original-primeline-manifest.json", "core-coalescing-benchmark.json"):
        audit["files"][name] = (graphs / name).stat().st_size
    audit_path.write_text(json.dumps(audit))
    (graphs / worker.MANIFEST).write_text(json.dumps(worker.create_manifest(source / "checkpoint.nemo", graphs)))
    if drift is None:
        worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)
    else:
        with pytest.raises(worker.common.AdapterError, match="coalesced artifact"):
            worker.verify_artifacts(source / "checkpoint.nemo", graphs, require_local_attention=True)


@pytest.mark.parametrize("core", [1024, 2048, 4096])
@pytest.mark.parametrize("frames", [1, 255, 256, 257, 1023, 1024, 1025,
                                    2047, 2048, 2049, 4095, 4096, 4097, 8193])
def test_layered_windows_compose_attention_and_convolution_halos(frames, core, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(worker, "phase_marker", lambda value: None)
    monkeypatch.setitem(worker.LOCAL_LAYERS, "core_encoder_frames", core)
    original = np.sin(np.arange(frames, dtype=np.float32) / 31)[None, None, :]
    lengths = np.array([frames], dtype=np.int64)
    def layer(value):
        # Dependencies model the actual ordering: pointwise FFN, +/-256
        # attention, then radius-four convolution, then pointwise FFN/norm.
        padded = np.pad(value, ((0, 0), (0, 0), (256, 256)))
        count = np.pad(np.ones_like(value), ((0, 0), (0, 0), (256, 256)))
        attention = (padded[:, :, :value.shape[-1]] + value + padded[:, :, 512:]) / (
            count[:, :, :value.shape[-1]] + 1 + count[:, :, 512:])
        residual = np.tanh(attention + value)
        conv_pad = np.pad(residual, ((0, 0), (0, 0), (4, 4)))
        return np.tanh(residual + (conv_pad[:, :, :-8] + residual + conv_pad[:, :, 8:]) / 3).astype(np.float32)
    calls = []
    class Layer:
        def __init__(self, index):
            self.index = index
        def run(self, names, inputs):
            value = inputs["audio_signal"]
            calls.append((self.index, value.shape[-1]))
            return layer(value), inputs["length"]
    expected = original.copy()
    for _ in range(24):
        expected = layer(expected)
    actual, output_lengths = worker.bounded_layer_encode([Layer(index) for index in range(24)], original.copy(), lengths)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
    np.testing.assert_array_equal(output_lengths, lengths)
    assert max(size for _, size in calls) <= core + 260 * 2

@pytest.mark.parametrize("core", [1024, 2048, 4096])
@pytest.mark.parametrize("valid_delta", [-1, 0, 1])
def test_layered_windows_keep_global_valid_length_at_core_and_padded_tail(core, valid_delta, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(worker, "phase_marker", lambda value: None)
    monkeypatch.setitem(worker.LOCAL_LAYERS, "core_encoder_frames", core)
    frames, valid = 2 * core + 1, core + valid_delta
    lengths = np.array([valid], dtype=np.int64)
    original = np.arange(frames, dtype=np.float32)[None, None, :]
    altered = original.copy()
    altered[:, :, valid:] = 1e6

    class MaskedLayer:
        def run(self, names, inputs):
            value, length = inputs["audio_signal"], inputs["length"]
            masked = np.where(np.arange(value.shape[-1])[None, None, :] < length[0], value, 0)
            return masked, length

    results = []
    for embeddings in (original, altered):
        layers = [MaskedLayer() for _ in range(24)]
        hidden, actual_length = worker.bounded_layer_encode(layers, embeddings.copy(), lengths)
        np.testing.assert_array_equal(actual_length, lengths)
        assert hidden.shape == embeddings.shape
        assert np.count_nonzero(hidden[:, :, valid:]) == 0
        results.append(hidden.copy())
    np.testing.assert_array_equal(results[0], results[1])



def test_compute_markers_exclude_source_content(capsys):
    worker.phase_marker({"stage": "encoder_layer", "layer": 2, "completed": 1024,
                         "input_frames": 1544, "private_text": "secret", "input_path": "secret.wav"})
    captured = capsys.readouterr()
    assert not captured.out
    value = json.loads(captured.err)
    assert value["event"] == "primeline_compute"
    assert value["rss_bytes"] > 0 and value["peak_rss_bytes"] > 0
    assert "secret" not in captured.err
