import io
import json
from pathlib import Path

import pytest

from alignment.backends import digest
from alignment.worker import Session, serve
from test_batch import PersistentFake, ProgressFake, batch_inputs


def lines(entries):
    return "".join(json.dumps(entry) + "\n" for entry in entries)


def responses(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


@pytest.fixture
def batch(tmp_path):
    PersistentFake.loads = 0
    return batch_inputs(tmp_path)


def test_two_requests_one_process_one_model_load(batch):
    entries = batch["requests"]
    out = io.StringIO()
    code = serve(batch["resources"], None, factory=PersistentFake,
                 in_stream=io.StringIO(lines(entries)), out_stream=out)
    assert code == 0
    assert PersistentFake.loads == 1
    assert responses(out) == [
        {"key": entry["key"], "output_sha256": digest(Path(entry["output"]))}
        for entry in entries]
    for entry in entries:
        assert Path(entry["output"]).is_file()


def test_model_load_is_lazy_and_happens_after_the_first_valid_request(batch):
    entry = batch["requests"][0]
    out = io.StringIO()
    code = serve(batch["resources"], None, factory=PersistentFake,
                 in_stream=io.StringIO('{"key": "broken"}\n'), out_stream=out)
    assert code == 0
    assert PersistentFake.loads == 0
    assert "error" in responses(out)[0]
    assert not Path(entry["output"]).exists()


def test_bad_request_error_line_does_not_stop_the_worker(batch):
    entries = batch["requests"]
    out = io.StringIO()
    stream = io.StringIO(
        "not json\n"
        + json.dumps({"key": "bad", "request": [], "output": entries[0]["output"]}) + "\n"
        + json.dumps(entries[1]) + "\n")
    assert serve(batch["resources"], None, factory=PersistentFake,
                 in_stream=stream, out_stream=out) == 0
    first, second, third = responses(out)
    assert first["type"] == "JSONDecodeError" and "key" not in first
    assert second["key"] == "bad" and second["error"]
    assert third == {"key": entries[1]["key"],
                     "output_sha256": digest(Path(entries[1]["output"]))}
    assert not Path(entries[0]["output"]).exists()


def test_blank_lines_are_padding_and_eof_after_an_error_exits_zero(batch):
    entry = batch["requests"][0]
    out = io.StringIO()
    code = serve(batch["resources"], None, factory=PersistentFake,
                 in_stream=io.StringIO("\n  \n" + json.dumps(entry) + "\n\n"), out_stream=out)
    assert code == 0
    assert [event["key"] for event in responses(out)] == [entry["key"]]


def test_request_outputs_may_not_overwrite_the_resources_file(batch, tmp_path):
    resources = tmp_path/"resources.json"
    resources.write_text(json.dumps(batch["resources"]))
    entry = {**batch["requests"][0], "output": str(resources)}
    out = io.StringIO()
    assert serve(batch["resources"], resources, factory=PersistentFake,
                 in_stream=io.StringIO(json.dumps(entry) + "\n"), out_stream=out) == 0
    assert "error" in responses(out)[0]
    assert json.loads(resources.read_text()) == batch["resources"]


def test_progress_events_are_opt_in_and_precede_the_result(batch):
    entry = batch["requests"][0]
    events = []
    out = io.StringIO()
    assert serve(batch["resources"], None, factory=ProgressFake, progress=events.append,
                 in_stream=io.StringIO(json.dumps(entry) + "\n"), out_stream=out) == 0
    assert events[0] == {"event": "progress", "key": entry["key"], "operation": "mms_load"}
    assert events[-1]["event"] == "metrics" and events[-1]["key"] == entry["key"]
    assert all(event["key"] == entry["key"] for event in events)
    assert responses(out) == [{"key": entry["key"],
                               "output_sha256": digest(Path(entry["output"]))}]


def test_session_reuses_one_backend_and_keeps_captured_artifacts():
    loads = []

    def factory(resources, limits):
        loads.append(limits)
        return object()

    session = Session(factory)
    session.begin("a", None)
    first = session.shared_factory({"schema_version": 1}, {"threads": 1})
    session.begin("b", None)
    assert session.shared_factory({"schema_version": 1}, {"threads": 1}) is first
    assert len(loads) == 1


def test_cli_serve_reads_stdin_and_writes_one_line_per_request(batch, monkeypatch, capsys):
    import alignment.worker as worker
    entries = batch["requests"]
    resources_path = Path(entries[0]["output"]).parent/"resources.json"
    resources_path.write_text(json.dumps(batch["resources"]))
    monkeypatch.setattr(worker, "LocalBackend", PersistentFake)
    monkeypatch.setattr("sys.argv", ["worker", "--serve", "--resources", str(resources_path)])
    monkeypatch.setattr("sys.stdin", io.StringIO(lines(entries[:1]) + "not json\n"))
    assert worker.main() == 0
    captured = capsys.readouterr()
    answered = [json.loads(line) for line in captured.out.splitlines()]
    assert answered[0] == {"key": entries[0]["key"],
                           "output_sha256": digest(Path(entries[0]["output"]))}
    assert answered[1]["type"] == "JSONDecodeError"


@pytest.mark.parametrize("argv", [
    ["--serve", "--output", "/tmp/out.json", "--resources", "/tmp/resources.json"],
    ["--serve"],
    ["--serve", "--resources", "/tmp/resources.json", "--profile-output", "/tmp/new-profile.json"],
])
def test_cli_rejects_incoherent_serve_arguments(argv, monkeypatch, capsys):
    import alignment.worker as worker
    monkeypatch.setattr("sys.argv", ["worker", *argv])
    with pytest.raises(SystemExit) as error:
        worker.main()
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
