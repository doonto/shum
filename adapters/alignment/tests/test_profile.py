import json
from pathlib import Path

import pytest

from alignment.core import AlignmentError, Profile, Telemetry, measured, profile_span, text_hash
from alignment.worker import load_json, process_batch, run
from test_batch import batch_inputs, PersistentFake
from test_worker import RESOURCES, XlsrFake


def test_exclusive_clocks_do_not_double_count(monkeypatch):
    import alignment.core as core
    monkeypatch.setattr(core.time, "perf_counter", iter([0, 1, 3, 5]).__next__)
    monkeypatch.setattr(core.time, "process_time", iter([0, 2, 6, 10]).__next__)
    with Profile() as profile:
        with profile_span("parent"):
            with profile_span("child"):
                pass
    stages = profile.report()["stages"]
    assert stages["parent"]["inclusive_wall_seconds"] == 5
    assert stages["parent"]["exclusive_wall_seconds"] == 3
    assert stages["child"]["exclusive_wall_seconds"] == 2
    assert sum(s["exclusive_cpu_seconds"] for s in stages.values()) == 10


def test_disabled_profile_does_not_read_clocks(monkeypatch):
    import alignment.core as core
    def fail():
        raise AssertionError("disabled profiling read a clock")
    monkeypatch.setattr(core.time, "perf_counter", fail)
    @measured("test")
    def identity(value):
        with profile_span("child"):
            return value
    assert identity(42) == 42


def test_operational_nested_accounting_is_delta_and_restores_context(monkeypatch):
    import alignment.core as core
    monkeypatch.setattr(core.time, "perf_counter", iter([0, 1, 3, 5]).__next__)
    monkeypatch.setattr(core.time, "process_time", iter([0, 2, 6, 10]).__next__)
    events = []
    with Telemetry(events.append) as telemetry:
        with profile_span("parent"):
            with profile_span("child"):
                pass
        telemetry.flush()
        telemetry.flush()
    assert events[0]["parent"]["inclusive_wall_seconds"] == 5
    assert events[0]["parent"]["exclusive_wall_seconds"] == 3
    assert sum(row["exclusive_cpu_seconds"] for row in events[0].values()) == 10
    assert all(row["calls"] == 0 for row in events[1].values())
    assert core._TELEMETRY.get() is None


def test_operational_cancellation_accounting_without_profile():
    events = []
    with Telemetry(events.append) as telemetry:
        with pytest.raises(KeyboardInterrupt):
            with profile_span("window"):
                raise KeyboardInterrupt
        telemetry.flush()
    assert events[-1]["window"]["calls"] == 1
    assert events[-1]["window"]["failed_calls"] == 1


def test_exception_and_cancellation_recorded_context_restored():
    for error in (ValueError("failure"), KeyboardInterrupt()):
        with Profile() as profile:
            with pytest.raises(type(error)):
                with profile_span("failed"):
                    raise error
        assert profile.report()["stages"]["failed"]["failed_calls"] == 1
    with Profile():
        with pytest.raises(AlignmentError, match="nested"):
            with Profile():
                pass
    with Profile():
        pass


def test_batch_profile_preserves_outputs_protocol_and_bounds(tmp_path):
    batch = batch_inputs(tmp_path)
    events = list(process_batch(batch, PersistentFake))
    baseline = [Path(e["output"]).read_bytes() for e in batch["requests"]]
    with Profile(2) as profile:
        actual = list(process_batch(batch, PersistentFake))
    assert actual == events
    assert baseline == [Path(e["output"]).read_bytes() for e in batch["requests"]]
    report = profile.report()
    assert len(report["windows"]) == 2
    assert report["stages"]["window"]["calls"] == 2
    assert report["stages"]["json_write_fsync"]["calls"] == 2
    for window in report["windows"]:
        assert window["counts"]["lexical_units"] == 1
        assert window["counts"]["mms_encoder_calls"] == 1
        assert "json_write_fsync" not in window["stages"]
    assert "same-source" not in json.dumps(report)
    assert "ein" not in json.dumps(report)
    assert report["process_peak_rss_bytes"] > 0
    with Profile(1) as bounded:
        iterator = process_batch(batch, PersistentFake)
        next(iterator)
        with pytest.raises(AlignmentError, match="window limit"):
            next(iterator)
    assert len(bounded.windows) == 1


def test_cli_sidecar_and_batch_preflight(tmp_path, monkeypatch, capsys):
    import alignment.worker as worker
    batch = batch_inputs(tmp_path)
    batch_path = tmp_path/"batch.json"
    batch_path.write_text(json.dumps(batch))
    actual = worker.process_batch
    monkeypatch.setattr(worker, "process_batch",
        lambda b, **kwargs: actual(b, PersistentFake, **kwargs))
    profile_path = tmp_path/"profile.json"
    arguments = ["worker", "--batch-request", str(batch_path), "--profile-output", str(profile_path)]
    monkeypatch.setattr("sys.argv", arguments)
    assert worker.main() == 0
    assert len(capsys.readouterr().out.splitlines()) == 2
    assert load_json(profile_path)["stages"]["json_write_fsync"]["calls"] == 2
    monkeypatch.setattr("sys.argv", arguments + ["--profile-max-windows", "1",
                                             "--profile-output", str(tmp_path/"bounded.json")])
    PersistentFake.loads = 0
    assert worker.main() == 1
    assert PersistentFake.loads == 0
    assert "exceeds window limit" in capsys.readouterr().err
    assert load_json(tmp_path/"bounded.json")["windows"] == []


@pytest.mark.parametrize("maximum", [0, 17, True, 1.5])
def test_invalid_profile_bound(maximum):
    with pytest.raises(AlignmentError):
        Profile(maximum)


def test_cli_profile_output_collision_rejected(tmp_path, monkeypatch):
    import alignment.worker as worker
    output = str(tmp_path/"result.json")
    monkeypatch.setattr("sys.argv", ["worker", "--request", "/request",
                                    "--resources", "/resources", "--output", output,
                                    "--profile-output", output])
    with pytest.raises(SystemExit):
        worker.main()


@pytest.mark.parametrize("source_count,language", [(1, "de"), (2, "de"), (1, "ru")])
def test_fallback_demand_counts_do_not_change_decisions(tmp_path, source_count, language):
    request = batch_inputs(tmp_path)["requests"][0]["request"]
    text = "Dialogs!"
    request["sources"] = [{"source_id": str(i), "text": text,
                           "source_text_sha256": text_hash(text), "language": language}
                          for i in range(source_count)]
    resources = {**RESOURCES, "xlsr": {"languages": ["de"]}}
    expected = run(request, resources, XlsrFake)
    with Profile(1) as profile:
        assert run(request, resources, XlsrFake) == expected
    counts = profile.windows[0]["counts"]
    assert counts["mms_unresolved_units"] == source_count
    assert counts["pre_xlsr_unresolved_units"] == source_count
    assert counts["final_xlsr_units"] == (source_count if language == "de" else 0)
    assert counts["final_unresolved_units"] == (0 if language == "de" else source_count)
    assert counts.get("xlsr_fallback_sources", 0) == (source_count if language == "de" else 0)
    assert counts["initial_unsupported_units"] == source_count
    assert counts.get("xlsr_attempted_unsupported_units", 0) == (source_count if language == "de" else 0)
    assert counts["xlsr_additions"] == (source_count if language == "de" else 0)
    assert counts["xlsr_final_retained_units"] == (source_count if language == "de" else 0)


@pytest.mark.parametrize("rejected", [False, True])
def test_initial_mms_reason_to_xlsr_addition_and_retention_is_counters_only(
        tmp_path, monkeypatch, rejected):
    import alignment.worker as worker
    request = batch_inputs(tmp_path)["requests"][0]["request"]
    text = "Dialogs!"
    request["sources"][0].update(text=text, source_text_sha256=text_hash(text))
    reasons = ["no_forced_complete_identity_or_tdt_temporal_match",
               "no_independent_speech_support"]
    monkeypatch.setattr(worker, "gate", lambda *args: ([None], [list(reasons)]))
    monkeypatch.setattr(worker, "cross_unit_conflicts", lambda proposals: {0} if rejected else set())
    resources = {**RESOURCES, "xlsr": {"languages": ["de"]}}
    expected = worker.run(request, resources, XlsrFake)
    with Profile(1) as profile:
        assert worker.run(request, resources, XlsrFake) == expected
    counts = profile.windows[0]["counts"]
    for reason in reasons:
        assert counts[f"initial_unsupported_mms_reason:{reason}"] == 1
        assert counts[f"xlsr_attempted_mms_reason:{reason}"] == 1
        assert counts[f"xlsr_added_mms_reason:{reason}"] == 1
        assert counts.get(f"xlsr_final_retained_mms_reason:{reason}", 0) == int(not rejected)
    assert counts["xlsr_attempted_unsupported_units"] == 1
    assert counts["xlsr_evaluated_units"] == 1
    assert counts["xlsr_additions"] == 1
    assert counts["xlsr_final_retained_units"] == int(not rejected)
    assert counts["xlsr_final_removed_units"] == int(rejected)
    assert text not in json.dumps(profile.report())
    assert request["sources"][0]["source_id"] not in json.dumps(counts)
    unit = expected["sources"][0]["units"][0]
    assert unit["quality_rejections"] == (
        ["cross_unit_uncertainty_envelope_regression"] if rejected else [])


def test_reason_histogram_deduplicates_per_unit_and_never_leaks_unknown_text():
    from alignment.worker import count_initial_reasons
    reason = "no_independent_speech_support"
    with Profile(1) as profile:
        profile.window()
        count_initial_reasons("initial_unsupported", [0], [[reason, reason, "private source text"]])
    counts = profile.windows[0]["counts"]
    assert counts[f"initial_unsupported_mms_reason:{reason}"] == 1
    assert counts["initial_unsupported_mms_reason:other_mms_rejection"] == 1
    assert "private source text" not in json.dumps(profile.report())


def test_present_tdt_lexical_identity_does_not_hide_temporal_rejection():
    from alignment.core import gate
    from alignment.worker import count_initial_reasons
    from test_worker import row
    proposals, reasons = gate(
        [{"text": "ein"}], [row("ein")],
        [{"character": "x", "frames": [10, 11]}],
        [{"text": "ein", "anchors": [0.8]}],
        [{"start": 0, "end": 2}], 2, -4.68, 10000)
    assert proposals == [None]
    with Profile(1) as profile:
        profile.window()
        count_initial_reasons("initial_unsupported", [0], reasons)
    assert profile.windows[0]["counts"][
        "initial_unsupported_mms_reason:no_forced_complete_identity_or_tdt_temporal_match"] == 1
