import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cpu_profile_study as meter


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.setattr(meter, "cpu_limits", lambda: {"effective_cpu_capacity": 24})
    monkeypatch.setattr(meter, "verify_stats", lambda passport: None)
    monkeypatch.setattr(meter, "foreign_model_processes", lambda excluded, roots=(): [])
    monkeypatch.setattr(meter.BackgroundCPU, "initial", lambda self: 4.0)
    monkeypatch.setattr(meter.BackgroundCPU, "observe", lambda self, roots: 4.0)
    monkeypatch.setattr(meter.study, "resource_reason", lambda current, initial: None)
    monkeypatch.setattr(meter, "sample", lambda roots: {
        "available_kib": 16 * 1024 * 1024,
        "rss_kib": 0,
        "owned_pids": [],
        "live_processes": 0,
        "kernel_threads": 0,
    })
    spec = {
        "component": "diarization",
        "processes": 1,
        "threads": 8,
        "limit_seconds": 10,
        "estimated_peak_mib": 1024,
        "duration_seconds": 1,
        "full_corpus": False,
        "command": [
            sys.executable, "-c",
            "import json,sys; from pathlib import Path; "
            "t=[dict(start=0.0,end=1.0,speaker='SPEAKER_00')]; "
            "Path(sys.argv[1]).write_text(json.dumps(dict(turns=t,exclusive_turns=t)))",
            "{output}",
        ],
    }
    return spec, {"session_deadline_epoch": float("inf")}


def test_background_load_blocks_by_default(tmp_path, trial):
    spec, passport = trial
    report = meter.run(spec, tmp_path / "trial", passport)
    assert report["status"] == "blocked"
    assert report["reason"] == "foreign_heavy_cpu"
    assert report["background_cpu_policy"] == "abort_on_interference"
    assert report["owned_pids"] == []


def test_background_override_retains_telemetry_and_cleanup(tmp_path, trial):
    spec, passport = trial
    report = meter.run(spec, tmp_path / "trial", passport, ignore_background_cpu=True)
    assert report["status"] == "complete", report["reason"]
    assert report["background_cpu_policy"] == "telemetry_only"
    assert report["initial_background_cpu_cores"] == 4.0
    assert all(s["background_cpu_cores"] == 4.0 for s in report["resource_samples"])
    assert report["cleanup_verified"]
    assert report["completed_indices"] == [0]
    assert not report["full_speed_gate"]
    persisted = json.loads((tmp_path / "trial" / "summary.json").read_text())
    assert persisted["background_cpu_policy"] == "telemetry_only"


def test_background_override_still_blocks_foreign_model(tmp_path, trial, monkeypatch):
    spec, passport = trial
    monkeypatch.setattr(
        meter, "foreign_model_processes", lambda excluded, roots=(): [{"pid": 123}],
    )
    report = meter.run(spec, tmp_path / "trial", passport, ignore_background_cpu=True)
    assert report["status"] == "blocked"
    assert report["reason"] == "foreign_model_running"


def test_background_override_still_enforces_memory_reserve(tmp_path, trial, monkeypatch):
    spec, passport = trial
    monkeypatch.setattr(meter, "sample", lambda roots: {"available_kib": 4096 * 1024})
    report = meter.run(spec, tmp_path / "trial", passport, ignore_background_cpu=True)
    assert report["status"] == "blocked"
    assert report["reason"] == "insufficient_memory_plus_4_gib_reserve"


def test_background_override_still_enforces_resource_abort(tmp_path, trial, monkeypatch):
    spec, passport = trial
    monkeypatch.setattr(meter.study, "resource_reason", lambda current, initial: "own_swap")
    report = meter.run(spec, tmp_path / "trial", passport, ignore_background_cpu=True)
    assert report["status"] == "resource_abort"
    assert report["reason"] == "own_swap"
    assert report["cleanup_verified"]


def test_background_override_still_enforces_deadline(tmp_path, trial):
    spec, passport = trial
    spec = {**spec, "limit_seconds": 0.01,
            "command": [sys.executable, "-c", "import time; time.sleep(10)"]}
    report = meter.run(spec, tmp_path / "trial", passport, ignore_background_cpu=True)
    assert report["status"] == "timeout"
    assert report["reason"] == "absolute_worker_deadline"
    assert report["cleanup_verified"]


def test_new_owned_model_child_is_not_foreign(monkeypatch):
    table = {
        100: {"ppid": 1, "pgid": 100, "state": "S", "name": "python3"},
        101: {"ppid": 100, "pgid": 101, "state": "S", "name": "python3"},
        102: {"ppid": 101, "pgid": 102, "state": "S", "name": "python3"},
        103: {"ppid": 1, "pgid": 100, "state": "S", "name": "python3"},
        200: {"ppid": 1, "pgid": 200, "state": "S", "name": "python3"},
    }
    monkeypatch.setattr(meter, "process_table", lambda: table)
    monkeypatch.setattr(
        meter.Path, "read_bytes",
        lambda path: b"python3\0/adapters/diarization/main.py\0--model\0/models/test\0--input\0audio.wav",
    )
    assert meter.foreign_model_processes([], roots={100}) == [
        {"pid": 200, "name": "python3"},
    ]
