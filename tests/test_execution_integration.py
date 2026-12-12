"""Execution integration against the real CLI and local, synthetic adapters."""

import fcntl
import hashlib
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import termios
import time
from pathlib import Path

import pytest

from test_api_integration import BINARY, installation, mock_config, request


def synthetic_audio(root, seconds=2):
    path = root / "synthetic.mp3"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
         "-i", f"sine=duration={seconds}", "-y", str(path)],
        check=True, timeout=20,
    )
    return path


def controlled_adapters(root, layout, *, roles=("primeline",), llm=False, delays=None):
    config = mock_config(root, layout, roles=roles, llm=llm)
    config.write_text(config.read_text().replace("threads=1\n", "threads=1\nmax_in_flight=2\n"))
    (root / "asr-delays.json").write_text(json.dumps(delays or {}))
    (root / "asr.py").write_text(
        """import argparse,json,os,pathlib,subprocess,sys,time
p=argparse.ArgumentParser()
for key in ('engine','model','threads'): p.add_argument('--'+key)
p.add_argument('--serve',action='store_true')
a=p.parse_args()
root=pathlib.Path(__file__).parent
role=pathlib.Path(a.model).name
for line in sys.stdin:
    request=json.loads(line)
    index=request.get('index',0)
    with (root/'asr-starts.jsonl').open('a') as log:
        log.write(json.dumps({'role':role,'index':index})+'\\n')
    if (root/'spawn-child').exists() and index==0 and role=='primeline':
        (root/'owned-worker.pid').write_text(str(os.getpid()))
        child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],
                               stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
        (root/'owned-child.pid').write_text(str(child.pid))
    delays=json.loads((root/'asr-delays.json').read_text())
    remaining=delays.get(f'{role}:{index}',delays.get(role,0))
    while remaining>0:
        wait=min(remaining,0.25)
        time.sleep(wait)
        remaining-=wait
        with (root/'asr-heartbeats.jsonl').open('a') as log:
            log.write(json.dumps({'role':role,'index':index})+'\\n')
    response={'text':(root/'asr-text').read_text() if (root/'asr-text').exists() else 'Guten Tag '+role,'language':'de','segments':[]}
    if 'index' in request: response['index']=index
    print(json.dumps(response),flush=True)
    with (root/'asr-finishes.jsonl').open('a') as log:
        log.write(json.dumps({'role':role,'index':index})+'\\n')
"""
    )
    return config


def mock_embedding_hook(root):
    (root / "dia.py").write_text(
        """import argparse,json,pathlib,sys,time
p=argparse.ArgumentParser()
for key in ('model','input','threads','output'): p.add_argument('--'+key)
a=p.parse_args()
(pathlib.Path(__file__).parent/'dia-started').write_text('started')
for completed in (0,1,2,4):
    print(json.dumps(
        {'event':'shum.progress','version':1,'phase':'embeddings',
         'completed':completed,'total':4},
        separators=(',',':')),file=sys.stderr,flush=True)
    time.sleep(0.5)
pathlib.Path(a.output).write_text(json.dumps({'turns':[],'exclusive_turns':[]}))
"""
    )


def records(root, filename):
    path = root / filename
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def owned_child_alive(root):
    marker = root / "owned-child.pid"
    if not marker.exists():
        return False
    pid = int(marker.read_text())
    stat = Path(f"/proc/{pid}/stat")
    try:
        state = stat.read_text().split(") ", 1)[1][0]
    except FileNotFoundError:
        return False
    return state != "Z"


def owned_worker_alive(root):
    marker = root / "owned-worker.pid"
    if not marker.exists():
        return False
    pid = int(marker.read_text())
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return False
    return str(root / "asr.py").encode() in command


def await_condition(predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out waiting for synthetic adapter")


def pty_until(master, text, timeout=20):
    deadline = time.monotonic() + timeout
    output = ""
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master], [], [], 0.1)
        if ready:
            try:
                output += os.read(master, 65536).decode(errors="replace")
            except OSError:
                break
            if text in output:
                return output
    raise AssertionError(f"PTY did not show {text!r}: {output[-1500:]!r}")


def invoke(env, config, method, params):
    response, code = request(env, method, params, config)
    assert code == 0, response
    assert "error" not in response, response
    return response["result"]


def control_request(revision, request_id, action, *, confirmed=False, initiator=None):
    return {
        "version": 1, "request_id": request_id, "expected_revision": revision,
        "initiator": initiator or {"kind": "user"},
        "reason": "Synthetic operator test", "evidence": [{"source": "mock"}],
        "confirmed": confirmed, "action": action,
    }


def rejected(env, config, method, params, code):
    response, status = request(env, method, params, config)
    assert status == 1, response
    assert response["error"]["code"] == code, response
    return response["error"]


def start_api_workflow(env, config, project, source, step=None):
    params = {"project": project, "input": str(source)}
    if step is not None:
        params["step"] = step
    envelope = {"version": 1, "id": "background",
                "method": "workflow.step" if step else "workflow.start",
                "params": params}
    return subprocess.Popen(
        [str(BINARY), "--config", str(config), "api"],
        env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True,
    ), json.dumps(envelope) + "\n"


def finish_owned(child):
    try:
        stdout, stderr = child.communicate(timeout=45)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)
    return stdout, stderr


@pytest.mark.parametrize("enabled,step,estimate,expected", [
    (True, "review-flags", 1, True),
    (False, "review-flags", 1, False),
    (True, "asr:primeline", 1, False),
    (True, "review-flags", 1 << 50, False),
])
def test_diarization_overlap_respects_selection_budget_and_join(installation, enabled, step, estimate, expected):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("primeline",), llm=False)
    config.write_text(config.read_text().replace(
        "[resources]\n", f"[resources]\noverlap_diarization={str(enabled).lower()}\n"
    ) + f"diarization={estimate}\n")
    (root / "expect-overlap").write_text(str(expected))
    (root / "asr.py").write_text('''import argparse,json,pathlib,sys,time
p=argparse.ArgumentParser()
for key in ('engine','model','threads'): p.add_argument('--'+key)
p.add_argument('--serve',action='store_true');p.parse_args()
root=pathlib.Path(__file__).parent
for line in sys.stdin:
    request=json.loads(line)
    (root/'asr-started').touch()
    if (root/'expect-overlap').read_text()=='True':
        deadline=time.monotonic()+10
        while not (root/'dia-started').exists():
            if time.monotonic()>deadline: raise RuntimeError('independent stage did not start')
            time.sleep(0.02)
    (root/'asr-finished').touch()
    print(json.dumps({'text':'Guten Tag','language':'de','segments':[]}),flush=True)
''')
    (root / "dia.py").write_text('''import argparse,json,pathlib,time
p=argparse.ArgumentParser()
for key in ('model','input','threads','output'): p.add_argument('--'+key)
a=p.parse_args();root=pathlib.Path(__file__).parent
if (root/'expect-overlap').read_text()=='True':
    assert not (root/'asr-finished').exists(), 'diarization was serialized'
else:
    assert (root/'asr-finished').exists(), 'resource/selection guard was ignored'
(root/'dia-started').touch()
deadline=time.monotonic()+10
while not (root/'asr-finished').exists():
    if time.monotonic()>deadline: raise RuntimeError('ASR did not finish')
    time.sleep(0.02)
pathlib.Path(a.output).write_text(json.dumps({'turns':[],'exclusive_turns':[]}))
(root/'dia-finished').touch()
''')
    result = invoke(env, config, "workflow.step", {
        "project": "stage-overlap", "input": str(synthetic_audio(root)), "step": step,
    })
    assert result["outcome"] == "stage_complete"
    plan = invoke(env, config, "project.plan", {"project": "stage-overlap"})["plan"]
    if step.startswith("asr:"):
        assert not (root / "dia-started").exists()
        assert plan["stages"]["diarization"]["status"] == "not_started"
    else:
        assert (root / "dia-finished").exists()
        assert plan["stages"]["diarization"]["status"] == "ready"
        selected = plan["stages"]["review-flags"]["selected_attempt"]
        dependencies = plan["attempts"][selected]["dependencies"]
        assert {plan["attempts"][dependency]["step"] for dependency in dependencies} == {
            "asr:primeline", "diarization",
        }


def test_live_plan_read_during_parallel_out_of_order_completion(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout, delays={"primeline:0": 2.0})
    config.write_text(config.read_text().replace("max_asr_workers=1", "max_asr_workers=2"))
    with config.open("a") as file:
        file.write("[resources.asr_worker_counts]\nprimeline=2\n[resources.asr_worker_peak_mib]\nprimeline=1\n")
    source = synthetic_audio(root, seconds=56)
    child, payload = start_api_workflow(env, config, "parallel", source)
    try:
        child.stdin.write(payload)
        child.stdin.flush()
        await_condition(lambda: records(root, "asr-starts.jsonl"), timeout=20)
        live = invoke(env, config, "project.plan", {"project": "parallel"})
        assert live
        stdout, stderr = finish_owned(child)
        assert child.returncode == 0, stderr
        outcome = json.loads(stdout)
        assert outcome["result"]["outcome"] == "pending_review"
        started = records(root, "asr-starts.jsonl")
        finished = records(root, "asr-finishes.jsonl")
        assert {item["index"] for item in started} == {0, 1, 2}
        assert sorted(item["index"] for item in finished) == [0, 1, 2]
        assert [item["index"] for item in finished].index(1) < [
            item["index"] for item in finished
        ].index(0)
        assert invoke(env, config, "project.plan", {"project": "parallel"}) != live
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)


def test_diarization_embedding_hook_reports_actual_completed_batches(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    mock_embedding_hook(root)
    child, payload = start_api_workflow(env, config, "speaker-progress",
                                        synthetic_audio(root), step="diarization")
    try:
        child.stdin.write(payload)
        child.stdin.flush()
        await_condition(lambda: (root / "dia-started").exists(), timeout=20)
        observed = []

        def intermediate_progress():
            plan = invoke(env, config, "project.plan", {"project": "speaker-progress"})["plan"]
            observed.append(plan)
            stage = plan["stages"]["diarization"]
            return stage["numeric_total"] == 4 and 0 < stage["numeric_done"] < 4

        await_condition(intermediate_progress, timeout=10)
        live = observed[-1]["stages"]["diarization"]
        assert live["status"] == "running"
        stdout, stderr = finish_owned(child)
        assert child.returncode == 0, stderr
        assert json.loads(stdout)["result"]["outcome"] == "stage_complete"
        final = invoke(env, config, "project.plan",
                       {"project": "speaker-progress"})["plan"]["stages"]["diarization"]
        assert (final["numeric_done"], final["numeric_total"]) == (4, 4)
        assert "progress" in [event["kind"] for event in invoke(
            env, config, "project.events",
            {"project": "speaker-progress", "after": 0, "limit": 500},
        )["events"]]
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)


def test_pty_diarization_shows_phase_eta_and_measured_activity(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    mock_embedding_hook(root)
    script = root / "dia.py"
    script.write_text(
        script.read_text()
        .replace("in (0,1,2,4)", "in range(7)")
        .replace("'total':4", "'total':6")
        .replace("time.sleep(0.5)", "time.sleep(1)")
    )
    source = synthetic_audio(root)
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 160, 0, 0))
    child = None
    try:
        child = subprocess.Popen(
            [str(BINARY), "--config", str(config), "project", "run",
             "tty-diar-progress", "--input", str(source), "--step", "diarization"],
            stdin=slave, stderr=slave, stdout=subprocess.PIPE,
            env={**env, "TERM": "xterm", "NO_COLOR": "1"}, start_new_session=True,
        )
        os.close(slave)
        slave = None
        screen = pty_until(master, "Phase Approx. ETA", timeout=20)
        assert "embeddings" in screen
        assert "batches" in screen
        assert "Last measured advancement" not in screen
        assert "No measured advancement" not in screen
        assert "completion time unknown" not in screen
        assert "not proof of a hang" not in screen
        assert "ETA" in screen
        pty_until(master, "Selected stage completed successfully", timeout=15)
        stdout, _ = child.communicate(timeout=5)
        assert child.returncode == 0, stdout
        plan = invoke(env, config, "project.plan",
                      {"project": "tty-diar-progress"})["plan"]
        assert plan["stages"]["diarization"]["status"] == "ready"
        assert plan["stages"]["diarization"]["numeric_done"] == 6
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)
        if slave is not None:
            os.close(slave)
        os.close(master)


def test_diarization_without_hook_does_not_invent_completed_batches(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    (root / "dia.py").write_text(
        """import argparse,json,pathlib,time
p=argparse.ArgumentParser()
for key in ('model','input','threads','output'): p.add_argument('--'+key)
a=p.parse_args()
(pathlib.Path(__file__).parent/'dia-started').write_text('started')
time.sleep(1.2)
pathlib.Path(a.output).write_text(json.dumps({'turns':[],'exclusive_turns':[]}))
"""
    )
    child, payload = start_api_workflow(env, config, "unknown-embedding-progress",
                                        synthetic_audio(root), step="diarization")
    try:
        child.stdin.write(payload)
        child.stdin.flush()
        await_condition(lambda: (root / "dia-started").exists(), timeout=20)
        live = invoke(env, config, "project.plan",
                      {"project": "unknown-embedding-progress"})["plan"]["stages"][
                          "diarization"]
        assert live["status"] == "running"
        assert live["numeric_total"] is None
        stdout, stderr = finish_owned(child)
        assert child.returncode == 0, stderr
        assert json.loads(stdout)["result"]["outcome"] == "stage_complete"
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)


def test_plan_and_local_asr_do_not_probe_provider_before_review(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout, llm=True, delays={"primeline": 2})
    child, payload = start_api_workflow(env, config, "deferred-review", synthetic_audio(root))
    try:
        child.stdin.write(payload)
        child.stdin.flush()
        await_condition(lambda: records(root, "asr-starts.jsonl"), timeout=20)
        assert records(root, "review-prompts.jsonl") == []
        plan = invoke(env, config, "project.plan", {"project": "deferred-review"})["plan"]
        assert plan["stages"]["review"]["status"] != "ready"
        assert records(root, "review-prompts.jsonl") == []
        stdout, stderr = finish_owned(child)
        assert child.returncode == 0, stderr
        assert json.loads(stdout)["result"]["outcome"] == "complete"
        assert records(root, "review-prompts.jsonl")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)


@pytest.mark.parametrize("overlap", [False, True])
def test_interrupted_running_attempt_is_not_reported_as_complete(installation, overlap):
    root, env, layout = installation
    config = controlled_adapters(root, layout, delays={"primeline": 12})
    if overlap:
        config.write_text(config.read_text().replace(
            "[resources]\n", "[resources]\noverlap_diarization=true\n"
        ) + "diarization=1\n")
        (root / "dia.py").write_text('''import argparse,json,os,pathlib,subprocess,sys
p=argparse.ArgumentParser()
for key in ('model','input','threads','output'): p.add_argument('--'+key)
a=p.parse_args();root=pathlib.Path(__file__).parent
if not (root/'resume-fast').exists():
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],
                           stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    (root/'dia-descendant.pid').write_text(str(child.pid))
    child.wait()
pathlib.Path(a.output).write_text(json.dumps({'turns':[],'exclusive_turns':[]}))
''')
    source = synthetic_audio(root)
    child = subprocess.Popen(
        [str(BINARY), "--config", str(config), "transcribe", str(source),
         "--output", "interrupted"],
        env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        await_condition(lambda: records(root, "asr-starts.jsonl"), timeout=20)
        await_condition(lambda: records(root, "asr-heartbeats.jsonl"), timeout=5)
        if overlap:
            await_condition(lambda: (root / "dia-descendant.pid").exists(), timeout=5)
        os.kill(child.pid, signal.SIGINT)
        child.communicate(timeout=5)
        plan = invoke(env, config, "project.plan", {"project": "interrupted"})["plan"]
        active = plan["stages"]["asr:primeline"]
        assert active["status"] != "ready"
        assert len(active["done"]) < len(active["units"])
        assert plan["stages"]["export"]["status"] != "ready"
        assert active["numeric_total"] is None or active["numeric_done"] < active["numeric_total"]
        if overlap:
            descendant = Path(f"/proc/{(root / 'dia-descendant.pid').read_text()}/stat")
            assert not descendant.exists() or descendant.read_text().split(") ", 1)[1][0] == "Z"
            assert plan["stages"]["diarization"]["status"] != "ready"
            (root / "resume-fast").touch()
        (root / "asr-delays.json").write_text("{}")
        resumed = invoke(env, config, "workflow.resume", {"project": "interrupted"})
        assert resumed["outcome"] == "pending_review"
        assert invoke(env, config, "project.plan", {"project": "interrupted"}
                      )["plan"]["stages"]["asr:primeline"]["status"] == "ready"
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)


def test_scoped_retry_queues_during_independent_running_role(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout, roles=("primeline", "flix"),
                                 delays={"primeline": 8})
    config.write_text(config.read_text().replace("max_asr_workers=1", "max_asr_workers=2"))
    child, payload = start_api_workflow(env, config, "retry-while-running",
                                        synthetic_audio(root, seconds=56))
    try:
        child.stdin.write(payload)
        child.stdin.flush()
        await_condition(lambda: len([item for item in records(root, "asr-finishes.jsonl")
                                     if item["role"] == "flix"]) == 3, timeout=30)
        await_condition(lambda: invoke(env, config, "project.plan", {"project": "retry-while-running"})[
            "plan"]["stages"]["asr:flix"]["status"] == "ready", timeout=10)
        before = invoke(env, config, "project.plan",
                        {"project": "retry-while-running"})["plan"]
        assert before["stages"]["asr:primeline"]["status"] == "running"
        retry = control_request(before["revision"], "retry-flix-three",
                                {"action": "retry", "step": "asr:flix",
                                 "fragments": [0, 1, 2], "parameters": {}})
        preview = invoke(env, config, "workflow.control_preview",
                         {"project": "retry-while-running", "request": retry})["preview"]
        assert preview["fragments"] == [0, 1, 2]
        receipt = invoke(env, config, "workflow.control",
                         {"project": "retry-while-running", "request": retry})["receipt"]
        assert receipt["state"] == "queued"
        assert invoke(env, config, "project.plan",
                      {"project": "retry-while-running"})["plan"]["stages"][
                          "asr:primeline"]["status"] == "running"
        stdout, stderr = finish_owned(child)
        assert child.returncode == 0, stderr
        assert json.loads(stdout)["result"]["outcome"] == "pending_review"
        after = invoke(env, config, "project.plan",
                       {"project": "retry-while-running"})["plan"]
        assert after["stages"]["asr:primeline"]["status"] == "ready"
        assert any(item["action"]["action"] == "retry" for item in after["decisions"])
        assert len([item for item in records(root, "asr-starts.jsonl")
                    if item["role"] == "flix"]) >= 6
        assert len([item for item in records(root, "asr-starts.jsonl")
                    if item["role"] == "primeline"]) == 3
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)


def test_cancel_owned_attempt_stops_spawned_descendant(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout, delays={"primeline": 15})
    (root / "spawn-child").write_text("")
    child, payload = start_api_workflow(env, config, "owned-cancel", synthetic_audio(root))
    unrelated = subprocess.Popen(
        [os.sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        child.stdin.write(payload)
        child.stdin.flush()
        await_condition(lambda: owned_child_alive(root), timeout=20)
        worker_pid = int((root / "owned-worker.pid").read_text())
        descendant_pid = int((root / "owned-child.pid").read_text())
        assert os.getpgid(descendant_pid) == worker_pid
        assert os.getpgid(unrelated.pid) != worker_pid
        plan = invoke(env, config, "project.plan", {"project": "owned-cancel"})["plan"]
        active_id = plan["stages"]["asr:primeline"]["active_attempt"]
        assert active_id
        cancel = control_request(plan["revision"], "cancel-owned-attempt", {
            "action": "cancel_attempt", "attempt_id": active_id,
        }, confirmed=True)
        invoke(env, config, "workflow.control", {"project": "owned-cancel", "request": cancel})
        await_condition(lambda: not owned_child_alive(root), timeout=10)
        result = invoke(env, config, "project.plan", {"project": "owned-cancel"})["plan"]
        assert result["attempts"][active_id]["status"] == "cancelled"
        assert "asr:primeline" not in result["skipped"]
        assert unrelated.poll() is None
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)
        if owned_child_alive(root):
            os.kill(int((root / "owned-child.pid").read_text()), signal.SIGTERM)
        if owned_worker_alive(root):
            os.kill(int((root / "owned-worker.pid").read_text()), signal.SIGTERM)
        if unrelated.poll() is None:
            unrelated.terminate()
        unrelated.communicate(timeout=5)


@pytest.mark.parametrize("key,action", [
    ("c", "cancel_attempt"),
    ("s", "skip"),
])
def test_pty_selection_requires_confirmation(installation, key, action):
    root, env, layout = installation
    config = controlled_adapters(root, layout, delays={"primeline": 25})
    source = synthetic_audio(root)
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
    child = None
    try:
        child = subprocess.Popen(
            [str(BINARY), "--config", str(config), "transcribe", str(source),
             "--output", "tty-control", "--asr", "primeline"],
            stdin=slave, stderr=slave, stdout=subprocess.PIPE, env={**env, "TERM": "xterm"},
            start_new_session=True,
        )
        os.close(slave)
        slave = None
        await_condition(lambda: records(root, "asr-starts.jsonl"), timeout=20)
        # Echoed operator input synchronizes prompts without pinning their labels.
        selection = b"s1\r" + key.encode() + b"\r"
        rejection = f"n{time.monotonic_ns()}"
        os.write(master, selection + rejection.encode())
        pty_until(master, rejection)
        os.write(master, b"\r")
        pty_until(master, source.name)
        assert not invoke(env, config, "project.plan", {"project": "tty-control"})["plan"]["decisions"]
        abandoned = rejection + "x"
        os.write(master, b"s" + abandoned.encode())
        pty_until(master, abandoned)
        os.write(master, b"\x1b")
        pty_until(master, source.name)
        assert not invoke(env, config, "project.plan", {"project": "tty-control"})["plan"]["decisions"]
        os.write(master, selection + b"y\r")
        await_condition(lambda: any(
            entry["action"]["action"] == action for entry in
            invoke(env, config, "project.plan", {"project": "tty-control"})["plan"]["decisions"]
        ), timeout=10)
        decisions = invoke(env, config, "project.plan", {"project": "tty-control"})["plan"]["decisions"]
        assert len(decisions) == 1
        assert decisions[0]["action"]["action"] == action
    finally:
        if child is not None:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)
        if slave is not None:
            os.close(slave)
        os.close(master)


@pytest.mark.parametrize("width,height", [(120, 40), (32, 8)])
def test_pty_left_aligned_pause_keeps_processing_and_interrupt_responsive(
    installation, width, height,
):
    root, env, layout = installation
    config = controlled_adapters(root, layout, delays={"primeline": 25})
    source = synthetic_audio(root)
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
    original_attributes = termios.tcgetattr(slave)
    child = None
    try:
        child = subprocess.Popen(
            [str(BINARY), "--config", str(config), "transcribe", str(source),
             "--output", "tty-pause", "--asr", "primeline"],
            stdin=slave, stderr=slave, stdout=slave,
            env={**env, "TERM": "xterm", "NO_COLOR": "1"},
            start_new_session=True,
        )
        os.close(slave)
        slave = None
        await_condition(lambda: records(root, "asr-starts.jsonl"))
        pty_until(master, "\x1b[2J")
        os.write(master, b"p")
        screen = pty_until(master, "Display paused")
        frame = screen.rsplit("\x1b[2J", 1)[-1]
        assert "\n" not in frame and "\r" not in frame
        positions = re.findall(r"\x1b\[(\d+);(\d+)H", frame)
        assert positions and all(int(column) == 1 for _, column in positions)
        assert [int(row) for row, _ in positions] == list(range(1, len(positions) + 1))
        assert len(positions) <= height
        rows = re.split(r"\x1b\[\d+;\d+H", frame)[1:]
        assert all(row and not row.startswith(" ") and len(row) <= width for row in rows)
        heartbeats = len(records(root, "asr-heartbeats.jsonl"))
        assert not select.select([master], [], [], 1.5)[0], "paused view still emits output"
        assert len(records(root, "asr-heartbeats.jsonl")) > heartbeats
        os.write(master, b"\x1b[B")
        pty_until(master, "Display paused")
        assert not select.select([master], [], [], 1.5)[0]
        os.write(master, b"s")
        pty_until(master, "Choose an active attempt")
        os.write(master, b"\x1b")
        pty_until(master, "Display paused")
        os.write(master, b"p")
        pty_until(master, "p pause updates")
        pty_until(master, "\x1b[2J", timeout=3)
        os.write(master, b"p")
        pty_until(master, "Display paused")
        os.write(master, b"\x03")
        child.communicate(timeout=10)
        assert child.returncode == 130
        assert termios.tcgetattr(master) == original_attributes
    finally:
        if child is not None:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)
        if slave is not None:
            os.close(slave)
        os.close(master)


@pytest.mark.parametrize("roles", [
    ("primeline",),
    ("primeline", "flix", "qwen", "meeting", "interview"),
])
def test_read_only_execution_methods_do_not_run_models(installation, roles):
    root, env, layout = installation
    config = controlled_adapters(root, layout, roles=roles)
    source = synthetic_audio(root)
    response = invoke(env, config, "workflow.step",
                      {"project": "plan-only", "step": "chunks", "input": str(source)})
    assert response["outcome"] == "stage_complete"
    plan = invoke(env, config, "project.plan", {"project": "plan-only"})
    events = invoke(env, config, "project.events",
                    {"project": "plan-only", "after": 0, "limit": 10})
    default_page = invoke(env, config, "project.events", {"project": "plan-only"})
    assert plan["plan"]["schema_version"] == 1
    assert all(f"asr:{role}" in plan["plan"]["stages"] for role in roles)
    assert plan["plan"]["stages"]["chunks"]["status"] == "ready"
    assert plan["plan"]["stages"]["chunks"]["numeric_total"] is not None
    assert events["after"] == 0 and events["events"]
    assert default_page["events"][:len(events["events"])] == events["events"]
    assert all(event["version"] == 1 and event["sequence"] > 0
               for event in events["events"])
    first = invoke(env, config, "project.events",
                   {"project": "plan-only", "after": 0, "limit": 1})
    assert len(first["events"]) == 1 and first["next_after"] == first["events"][0]["sequence"]
    if len(events["events"]) > 1:
        next_page = invoke(env, config, "project.events", {
            "project": "plan-only", "after": first["next_after"], "limit": 1,
        })
        assert next_page["events"][0]["sequence"] > first["next_after"]
    assert events["next_after"] == events["events"][-1]["sequence"]
    last = default_page["next_after"]
    replay = invoke(env, config, "project.events",
                    {"project": "plan-only", "after": last, "limit": 10})
    assert replay["events"] == [] and replay["next_after"] == last
    assert records(root, "asr-starts.jsonl") == []


def test_api_stream_is_clean_under_no_color_and_dumb_terminal(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    source = synthetic_audio(root)
    invoke(env, config, "workflow.step",
           {"project": "plain-stream", "step": "chunks", "input": str(source)})
    envelopes = [
        {"version": 1, "id": "plan", "method": "project.plan",
         "params": {"project": "plain-stream"}},
        {"version": 1, "id": "events", "method": "project.events",
         "params": {"project": "plain-stream", "after": 0, "limit": 2}},
    ]
    result = subprocess.run(
        [str(BINARY), "--config", str(config), "api"],
        input="".join(json.dumps(item) + "\n" for item in envelopes),
        text=True, capture_output=True, env={**env, "NO_COLOR": "1", "TERM": "dumb"},
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "\x1b[" not in result.stdout
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert [line["id"] for line in lines] == ["plan", "events"]
    assert all(line["version"] == 1 and "result" in line for line in lines)


@pytest.mark.parametrize("term,no_color", [("dumb", True), ("xterm", False)])
def test_noninteractive_workflow_emits_plain_text_not_terminal_escapes(
        installation, term, no_color):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    source = synthetic_audio(root)
    plain_env = {**env, "TERM": term}
    if no_color:
        plain_env["NO_COLOR"] = "1"
    else:
        plain_env.pop("NO_COLOR", None)
    result = subprocess.run(
        [str(BINARY), "--config", str(config), "project", "run", "plain-cli",
         "--step", "asr:primeline", "--input", str(source)],
        text=True, capture_output=True, env=plain_env,
        stdin=subprocess.DEVNULL, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "\x1b" not in result.stdout + result.stderr
    assert records(root, "asr-starts.jsonl")


def cli_transcribe(env, config, source, project, roles=None):
    command = [str(BINARY), "--config", str(config)]
    if roles is not None:
        command += ["--asr", ",".join(roles)]
    command += ["transcribe", str(source), "--output", project]
    return subprocess.run(
        command, text=True, capture_output=True, stdin=subprocess.DEVNULL,
        env={**env, "TERM": "dumb", "NO_COLOR": "1"}, timeout=30,
    )


def assert_compact_output(output):
    for hidden in ("Revision ", "insufficient data", "accuracy is unverified",
                   "Plan: known", "Automatic budget", "active none", "selected attempt",
                   "depends on:", "excluded from this run", "simultaneous models null"):
        assert hidden not in output, output
    assert all(not line.startswith(" ") for line in output.splitlines())


@pytest.mark.parametrize("roles", [
    ("meeting",),
    ("meeting", "interview"),
    ("one", "two", "three", "four", "five"),
])
def test_cli_final_summary_supports_dynamic_roles_and_cached_results(installation, roles):
    root, env, layout = installation
    config = controlled_adapters(root, layout, roles=roles, llm=True)
    source = synthetic_audio(root)
    result = cli_transcribe(env, config, source, "readable")
    assert result.returncode == 0, result.stderr
    assert_compact_output(result.stderr)
    assert Path(result.stdout.strip()).is_file()
    assert len(result.stdout.splitlines()) == 1
    final = result.stderr.split("Completed successfully\n")[-1]
    assert "Elapsed:" in final and "JSON:" in final
    positions = [final.index(label) for label in
                 ("Audio preparation:", "Audio chunks:", "ASR (", "Diarization:",
                  "Review preparation:", "LLM review:", "Export:")]
    assert positions == sorted(positions)
    assert all(f"ASR ({role}): Done · 1/1 fragments" in final for role in roles)
    assert {entry["role"] for entry in records(root, "asr-starts.jsonl")} == set(roles)
    if "qwen" not in roles:
        assert "qwen" not in result.stderr
    started = records(root, "asr-starts.jsonl")
    cached = cli_transcribe(env, config, source, "readable")
    assert cached.returncode == 0, cached.stderr
    assert_compact_output(cached.stderr)
    final = cached.stderr.split("Completed successfully\n")[-1]
    assert all(f"ASR ({role}): Cached" in final for role in roles)
    assert "Audio chunks: Cached · 0/" not in final
    assert not re.search(r"Cached.* · (?:<1|\d+)s", final)
    assert records(root, "asr-starts.jsonl") == started


def test_cli_selection_change_explains_recomputation_and_measures_process_completion(installation):
    root, env, layout = installation
    config = controlled_adapters(
        root, layout, roles=("meeting", "interview", "qwen"), llm=True,
        delays={"meeting": 1.1, "interview": 1.1, "qwen": 1.1},
    )
    with (root / "dia.py").open("a") as adapter:
        adapter.write("\nimport time\ntime.sleep(1.2)\n")
    source = synthetic_audio(root)
    before = time.monotonic()
    result = cli_transcribe(env, config, source, "role-change")
    measured = time.monotonic() - before
    assert result.returncode == 0, result.stderr
    final = result.stderr.split("Completed successfully\n")[-1]
    elapsed = re.search(r"^Elapsed: (\d+)s$", final, re.MULTILINE)
    assert elapsed, final
    assert 4 <= int(elapsed[1]) <= measured + 1, (final, measured)
    started = records(root, "asr-starts.jsonl")
    changed = cli_transcribe(env, config, source, "role-change", ("meeting", "interview"))
    assert changed.returncode == 0, changed.stderr
    assert "enabled ASR models changed" in changed.stderr
    assert_compact_output(changed.stderr)
    assert "ASR (qwen)" not in changed.stderr
    final = changed.stderr.split("Completed successfully\n")[-1]
    assert "Will run again" not in final and "requires recalculation" not in final
    assert "ASR (meeting): Cached" in final and "ASR (interview): Cached" in final
    assert "LLM review: Done" in final and "Export: Done" in final
    assert records(root, "asr-starts.jsonl") == started


def test_cli_pending_review_summary_keeps_checkpoints_and_resume_instructions(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout, llm=True)
    (root / "review.py").write_text(
        "import pathlib,sys\nsys.stdin.read()\npathlib.Path(sys.argv[1]).write_text('invalid JSON')\n"
    )
    result = cli_transcribe(env, config, synthetic_audio(root), "review-pending")
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""
    final = result.stderr.split("Waiting for LLM review\n")[-1]
    assert "Elapsed:" in final
    assert "Resume with: shum project resume" in final
    assert "Start a fresh review with:" in final
    assert "Completed successfully" not in final
    plan = invoke(env, config, "project.plan", {"project": "review-pending"})["plan"]
    assert plan["stages"]["asr:primeline"]["status"] == "ready"
    assert plan["stages"]["review"]["status"] == "pending_external"


def test_cli_worker_error_prints_failed_summary_without_success_or_running_rows(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    (root / "asr.py").write_text(
        "import sys\nsys.stderr.write('synthetic worker crash\\n')\nsys.exit(1)\n"
    )
    result = cli_transcribe(env, config, synthetic_audio(root), "worker-failed")
    assert result.returncode == 1, result.stderr
    assert result.stdout == ""
    final = result.stderr.split("Project failed\n")[-1]
    assert "Elapsed:" in final and "ASR (primeline): Failed" in final
    worker_log = Path(layout["projects"]) / "worker-failed/primeline/worker.stderr"
    assert str(worker_log) in result.stderr
    assert "synthetic worker crash" in worker_log.read_text()
    assert "Completed successfully" not in final and ": Running" not in final


@pytest.mark.parametrize("width,height", [(120, 40), (32, 8)])
def test_pty_restores_terminal_before_printing_fresh_final_summary(installation, width, height):
    root, env, layout = installation
    config = controlled_adapters(root, layout, delays={"primeline": 1.1}, llm=True)
    source = synthetic_audio(root)
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
    original_attributes = termios.tcgetattr(slave)
    child = None
    try:
        child = subprocess.Popen(
            [str(BINARY), "--config", str(config), "transcribe", str(source),
             "--output", "tty-final"],
            stdin=slave, stderr=slave, stdout=slave,
            env={**env, "TERM": "xterm", "NO_COLOR": "1"}, start_new_session=True,
        )
        os.close(slave)
        slave = None
        chunks = []
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.1)[0]:
                try:
                    chunks.append(os.read(master, 65536))
                except OSError:
                    break
            elif child.poll() is not None:
                break
        child.wait(timeout=5)
        assert child.returncode == 0
        screen = b"".join(chunks).decode(errors="replace")
        assert "\x1b[?1049h" in screen and "\x1b[?1049l" in screen
        final = screen.split("\x1b[?1049l")[-1]
        assert final.count("Completed successfully") == 1
        assert "ASR (primeline): Done" in final
        assert "LLM review: Done" in final and "Export: Done" in final
        assert "Elapsed:" in final and "JSON:" in final
        assert "\x1b" not in final
        assert_compact_output(final)
        assert termios.tcgetattr(master) == original_attributes
    finally:
        if child is not None:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)
        if slave is not None:
            os.close(slave)
        os.close(master)


def test_invalid_event_limits_fail_without_mutating_project(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    invoke(env, config, "workflow.step",
           {"project": "bounded", "step": "chunks", "input": str(synthetic_audio(root))})
    before = invoke(env, config, "project.plan", {"project": "bounded"})["plan"]
    for limit in (0, 501):
        rejected(env, config, "project.events",
                 {"project": "bounded", "after": 0, "limit": limit}, "invalid_params")
    after = invoke(env, config, "project.plan", {"project": "bounded"})["plan"]
    assert after == before


def test_control_preview_is_nonmutating_but_submission_requires_confirmation(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    invoke(env, config, "workflow.step",
           {"project": "preview", "step": "chunks", "input": str(synthetic_audio(root))})
    before = invoke(env, config, "project.plan", {"project": "preview"})["plan"]
    revision = before["revision"]
    chunks_attempt = next(id for id, attempt in before["attempts"].items()
                          if attempt["step"] == "chunks")
    unconfirmed = control_request(revision, "skip-without-confirmation",
                                  {"action": "skip", "step": "audio"})
    preview = invoke(env, config, "workflow.control_preview",
                     {"project": "preview", "request": unconfirmed})["preview"]
    assert preview["revision"] == revision and "audio" in preview["affected_steps"]
    rejected(env, config, "workflow.control",
             {"project": "preview", "request": unconfirmed}, "control_rejected")
    cases = (
        control_request(revision - 1, "stale",
                        {"action": "invalidate", "step": "chunks"}),
        control_request(revision, "duplicate-fragments",
                        {"action": "retry", "step": "asr:primeline",
                         "fragments": [0, 0], "parameters": {}}),
        control_request(revision, "unknown-fragments",
                        {"action": "retry", "step": "asr:primeline",
                         "fragments": [999], "parameters": {}}),
        control_request(revision, "bad-check-dependency",
                        {"action": "add_check", "step": "asr:primeline",
                         "dependencies": ["nonexistent"], "fragments": []}),
        control_request(revision, "cyclic-check-dependency",
                        {"action": "add_check", "step": "audio",
                         "dependencies": [chunks_attempt], "fragments": []}),
    )
    for item in cases:
        rejected(env, config, "workflow.control_preview",
                 {"project": "preview", "request": item}, "control_rejected")
    assert invoke(env, config, "project.plan", {"project": "preview"})["plan"] == before


def test_confirmed_skip_needs_explicit_restore_and_preserves_personal_config(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    source = synthetic_audio(root)
    invoke(env, config, "workflow.step",
           {"project": "skip-restore", "step": "chunks", "input": str(source)})
    initial = invoke(env, config, "project.plan", {"project": "skip-restore"})["plan"]
    before_config = config.read_bytes()
    skip = control_request(initial["revision"], "operator-skip-audio",
                           {"action": "skip", "step": "audio"}, confirmed=True)
    preview = invoke(env, config, "workflow.control_preview",
                     {"project": "skip-restore", "request": skip})["preview"]
    assert preview["revision"] == initial["revision"]
    assert "audio" in preview["affected_steps"]
    assert invoke(env, config, "project.plan", {"project": "skip-restore"})["plan"] == initial
    receipt = invoke(env, config, "workflow.control",
                     {"project": "skip-restore", "request": skip})["receipt"]
    assert receipt["request_id"] == skip["request_id"]
    assert receipt["state"] == "queued"
    assert invoke(env, config, "workflow.control",
                  {"project": "skip-restore", "request": skip})["receipt"] == receipt
    response, code = request(env, "workflow.resume", {"project": "skip-restore"}, config)
    assert code != 0 or response["result"]["outcome"] != "complete"
    skipped = invoke(env, config, "project.plan", {"project": "skip-restore"})["plan"]
    assert "audio" in skipped["skipped"]
    response, code = request(env, "workflow.resume", {"project": "skip-restore"}, config)
    assert code != 0 or response["result"]["outcome"] != "complete"
    assert "audio" in invoke(env, config, "project.plan",
                             {"project": "skip-restore"})["plan"]["skipped"]
    latest_revision = invoke(env, config, "project.plan",
                             {"project": "skip-restore"})["plan"]["revision"]
    restore = control_request(latest_revision, "operator-restore-audio",
                              {"action": "restore", "step": "audio"})
    invoke(env, config, "workflow.control",
           {"project": "skip-restore", "request": restore})
    invoke(env, config, "workflow.step",
           {"project": "skip-restore", "step": "chunks"})
    assert "audio" not in invoke(env, config, "project.plan",
                                  {"project": "skip-restore"})["plan"]["skipped"]
    assert config.read_bytes() == before_config


def test_retry_preserves_cached_attempt_and_selection_history(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    invoke(env, config, "workflow.step", {
        "project": "artifact-history", "step": "asr:primeline",
        "input": str(synthetic_audio(root)),
    })
    original = invoke(env, config, "project.plan", {"project": "artifact-history"})["plan"]
    initial_id = original["stages"]["asr:primeline"]["selected_attempt"]
    original_file = Path(layout["projects"]) / "artifact-history/primeline/00000.json"
    initial_bytes = original_file.read_bytes()
    retry = control_request(original["revision"], "retry-one-window",
                            {"action": "retry", "step": "asr:primeline",
                             "fragments": [0], "parameters": {}})
    invoke(env, config, "workflow.control",
           {"project": "artifact-history", "request": retry})
    invoke(env, config, "workflow.step",
           {"project": "artifact-history", "step": "asr:primeline"})
    after = invoke(env, config, "project.plan", {"project": "artifact-history"})["plan"]
    candidates = [id for id, attempt in after["attempts"].items()
                  if attempt["step"] == "asr:primeline" and id != initial_id
                  and attempt["status"] == "ready" and attempt["artifact"] is not None]
    assert candidates
    assert after["attempts"][initial_id]["artifact"] is not None
    assert original_file.read_bytes() == initial_bytes
    selected = control_request(after["revision"], "select-retry",
                               {"action": "select", "attempt_id": candidates[-1]})
    invoke(env, config, "workflow.control",
           {"project": "artifact-history", "request": selected})
    invoke(env, config, "workflow.step",
           {"project": "artifact-history", "step": "asr:primeline"})
    current = invoke(env, config, "project.plan", {"project": "artifact-history"})["plan"]
    assert current["stages"]["asr:primeline"]["selected_attempt"] == candidates[-1]
    assert current["attempts"][initial_id]["artifact"] is not None
    kinds = [event["kind"] for event in invoke(
        env, config, "project.events",
        {"project": "artifact-history", "after": 0, "limit": 500},
    )["events"]]
    assert "attempt_selected" in kinds


@pytest.mark.parametrize("step", ["asr:primeline", "review"])
def test_skipped_required_source_never_yields_verified_final_export(installation, step):
    root, env, layout = installation
    config = controlled_adapters(root, layout, llm=True)
    source = synthetic_audio(root)
    invoke(env, config, "workflow.step",
           {"project": "missing-source", "step": "chunks", "input": str(source)})
    plan = invoke(env, config, "project.plan", {"project": "missing-source"})["plan"]
    skip = control_request(plan["revision"], "skip-required", {
        "action": "skip", "step": step,
    }, confirmed=True)
    invoke(env, config, "workflow.control",
           {"project": "missing-source", "request": skip})
    response, code = request(env, "workflow.resume", {"project": "missing-source"}, config)
    assert code != 0 or response["result"]["outcome"] != "complete"
    project = Path(layout["projects"]) / "missing-source"
    assert not (project / "synthetic.txt").exists()
    result = invoke(env, config, "project.plan", {"project": "missing-source"})["plan"]
    assert step in result["skipped"]
    assert result["stages"]["export"]["status"] != "ready"
    if step == "asr:primeline":
        assert (project / "diarization.json").is_file()


def test_skipped_diarization_is_visible_as_limited_project(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    invoke(env, config, "workflow.step",
           {"project": "no-speakers", "step": "chunks", "input": str(synthetic_audio(root))})
    before = invoke(env, config, "project.plan", {"project": "no-speakers"})["plan"]
    control = control_request(before["revision"], "skip-speakers", {
        "action": "skip", "step": "diarization",
    }, confirmed=True)
    invoke(env, config, "workflow.control",
           {"project": "no-speakers", "request": control})
    invoke(env, config, "workflow.step", {"project": "no-speakers", "step": "chunks"})
    plan = invoke(env, config, "project.plan", {"project": "no-speakers"})["plan"]
    assert "diarization" in plan["skipped"]
    assert plan["stages"]["diarization"]["status"] == "skipped"
    assert plan["stages"]["export"]["status"] != "ready"
    assert not (Path(layout["projects"]) / "no-speakers/synthetic.txt").exists()


def test_non_user_retry_budget_rejects_fourth_request(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    invoke(env, config, "workflow.step", {
        "project": "bounded-retries", "step": "asr:primeline",
        "input": str(synthetic_audio(root)),
    })
    for index in range(3):
        revision = invoke(env, config, "project.plan",
                          {"project": "bounded-retries"})["plan"]["revision"]
        item = control_request(revision, f"rule-retry-{index}", {
            "action": "retry", "step": "asr:primeline",
            "fragments": [0], "parameters": {},
        }, initiator={"kind": "rule", "rule": "synthetic-test"})
        invoke(env, config, "workflow.control",
               {"project": "bounded-retries", "request": item})
        invoke(env, config, "workflow.step",
               {"project": "bounded-retries", "step": "asr:primeline"})
    plan = invoke(env, config, "project.plan", {"project": "bounded-retries"})["plan"]
    assert len([attempt for attempt in plan["attempts"].values()
                if attempt["step"] == "asr:primeline" and attempt["auto_retry"]]) == 3
    fourth = control_request(plan["revision"], "rule-retry-fourth", {
        "action": "retry", "step": "asr:primeline",
        "fragments": [0], "parameters": {},
    }, initiator={"kind": "rule", "rule": "synthetic-test"})
    rejected(env, config, "workflow.control_preview",
             {"project": "bounded-retries", "request": fourth}, "control_rejected")


@pytest.mark.parametrize("form", ["json", "fenced", "crlf", "mixed", "multiple", "schema", "indices"])
def test_review_wrapper_preserves_original_and_uses_existing_validation(installation, form):
    root, env, layout = installation
    config = controlled_adapters(root, layout, llm=True)
    (root / "review.py").write_text(
        """import json,pathlib,sys
prompt=json.load(sys.stdin)
form=FORM
body=json.dumps({'segments':[{'index':s['index'],'text':'Guten Tag','language':'de','gap':False}
                            for s in prompt['intervals']]})
if form=='schema': body='{"segments":null}'
if form=='indices': body=json.dumps({'segments':[{'index':999,'text':'Guten Tag','language':'de','gap':False}]})
if form in ('fenced','schema','indices'): body='```json\\n'+body+'\\n```'
if form=='crlf': body='```json\\r\\n'+body+'\\r\\n```'
if form=='mixed': body='Explanation\\n```json\\n'+body+'\\n```'
if form=='multiple': body='```json\\n'+body+'\\n```\\n```json\\n'+body+'\\n```'
pathlib.Path(__file__).with_name('original-review.txt').write_bytes(body.encode())
pathlib.Path(sys.argv[1]).write_bytes(body.encode())
""".replace("FORM", repr(form))
    )
    response, code = request(env, "workflow.start", {
        "project": "review-wrapper", "input": str(synthetic_audio(root)),
    }, config)
    project = Path(layout["projects"]) / "review-wrapper"
    originals = list(project.rglob("*.response-*.txt"))
    assert originals
    expected = (root / "original-review.txt").read_bytes()
    assert all(path.read_bytes() == expected for path in originals)
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in originals)
    valid = form in ("json", "fenced", "crlf")
    if valid:
        assert code == 0, response
        assert response["result"]["outcome"] == "complete"
        transcript = json.loads((project / "synthetic.json").read_text())
        assert transcript["segments"][0]["text"] == "Guten Tag"
    else:
        assert code != 0 or response["result"]["outcome"] != "complete"
        assert not (project / "synthetic.txt").exists()
        assert invoke(env, config, "project.plan", {"project": "review-wrapper"})["plan"]["stages"]["review"]["status"] != "ready"


@pytest.mark.parametrize("fail", [False, True])
def test_copilot_usage_survives_failure_and_resume_without_double_counting(installation, fail):
    root, env, layout = installation
    config = controlled_adapters(root, layout, llm=True)
    cli = root / "mock-copilot"
    cli.write_text(
        f"#!{os.sys.executable}\n" +
        """import json,pathlib,sys
args=sys.argv[1:]
prompt=args[args.index('--prompt')+1] if '--prompt' in args else sys.stdin.read()
if prompt.startswith('Reply with exactly SHUM_READY'):
    print('SHUM_READY')
    sys.exit(0)
assert args[args.index('--model')+1]=='requested-model'
assert args[args.index('--reasoning-effort')+1]=='medium'
usage=pathlib.Path(args[args.index('--usage-output-file')+1])
usage.write_text(json.dumps({'currentModel':'actual-model','modelMetrics':{
    'actual-model':{'usage':{'inputTokens':100,'outputTokens':25,
        'cacheReadTokens':40,'cacheWriteTokens':10,'reasoningTokens':5}}
}}))
with pathlib.Path(__file__).with_name('provider-calls').open('a') as log:
    log.write('call\\n')
if FAIL:
    print('synthetic provider failure',file=sys.stderr)
    sys.exit(7)
body=json.loads(prompt)
print(json.dumps({'segments':[{'index':s['index'],'text':'Guten Tag',
    'language':'de','gap':False} for s in body['intervals']]}))
""".replace("FAIL", repr(fail))
    )
    cli.chmod(0o700)
    original = config.read_text()
    original = original.replace(
        'provider="custom"\n' +
        f"program={json.dumps(os.sys.executable)}\n" +
        f"args={json.dumps([str(root / 'review.py'), '{output}'])}",
        'provider="copilot"\n' + f"program={json.dumps(str(cli))}\nargs=[]\n"
        'model="requested-model"\nreasoning_effort="medium"',
    )
    config.write_text(original)
    response, code = request(env, "workflow.start", {
        "project": "provider-usage", "input": str(synthetic_audio(root)),
    }, config)
    plan = invoke(env, config, "project.plan", {"project": "provider-usage"})["plan"]
    assert len(plan["review_requests"]) == 1
    timing = plan["stages"]["review"]["review_timing"]
    assert timing["attempt"] == plan["stages"]["review"]["selected_attempt"] or fail
    assert len(timing["requests"]) == 1
    measured = timing["requests"][0]
    assert measured["plan"]["fragments"] == [0]
    assert measured["plan"]["input_bytes"] > 0
    assert measured["started_at_millis"] is not None
    assert measured["elapsed_seconds"] > 0
    assert measured["succeeded"] is not fail
    report = next(iter(plan["review_requests"].values()))
    assert report["model"] == "actual-model"
    assert report["requested_reasoning_effort"] == "medium"
    assert report["reasoning_effort"] is None
    assert report["usage"] == {
        "input_tokens": 100, "output_tokens": 25, "cached_input_tokens": 40,
        "cache_write_input_tokens": 10, "reasoning_output_tokens": 5,
    }
    project = Path(layout["projects"]) / "provider-usage"
    sidecars = list((project / "reviews").glob("*.usage.json"))
    assert len(sidecars) == 1
    assert json.loads(sidecars[0].read_text()) == report
    assert sidecars[0].stat().st_mode & 0o777 == 0o600
    provider_exports = list((project / "reviews").glob("*.provider-usage.json"))
    assert len(provider_exports) == 1
    assert provider_exports[0].stat().st_mode & 0o777 == 0o600
    if fail:
        assert code != 0 or response["result"]["outcome"] != "complete"
        assert plan["stages"]["review"]["status"] != "ready"
    else:
        assert code == 0, response
        assert response["result"]["outcome"] == "complete"
        invoke(env, config, "workflow.resume", {"project": "provider-usage"})
        after = invoke(env, config, "project.plan", {"project": "provider-usage"})["plan"]
        assert after["review_requests"] == plan["review_requests"]
        assert after["stages"]["review"].get("review_timing") is None
        assert (root / "provider-calls").read_text() == "call\n"
        resumed = subprocess.run(
            [str(BINARY), "--config", str(config), "project", "resume", str(project)],
            env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
        )
        assert resumed.returncode == 0, resumed.stderr
        display = resumed.stdout + resumed.stderr
        assert "LLM model: actual-model" in display
        assert "LLM thinking effort: medium (requested)" in display
        assert "LLM tokens: 125" in display
        for removed in (
            "Last measured advancement", "No measured advancement",
            "completion time unknown", "not proof of a hang", "validated replies/s",
            "Diarization backend:", "Diarization configured threads:", "Diarization model:",
        ):
            assert removed not in display
        assert "1/1 requests completed" not in display
        assert (root / "provider-calls").read_text() == "call\n"
        assert any(event["kind"] == "llm_usage" for event in invoke(
            env, config, "project.events",
            {"project": "provider-usage", "after": 0, "limit": 500},
        )["events"])


def test_pty_review_shows_actual_request_counts_without_save_rate(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout, llm=True)
    (root / "review.py").write_text(
        "import json,pathlib,sys,time\n"
        "prompt=json.load(sys.stdin)\n"
        "time.sleep(2)\n"
        "pathlib.Path(sys.argv[1]).write_text(json.dumps({'segments':"
        "[{'index':s['index'],'text':'Guten Tag','language':'de','gap':False}"
        " for s in prompt['intervals']]}))\n"
    )
    source = synthetic_audio(root)
    for step in ("asr:primeline", "diarization", "review-flags"):
        invoke(env, config, "workflow.step", {
            "project": "tty-review-requests", "step": step, "input": str(source),
        })
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 160, 0, 0))
    child = None
    try:
        child = subprocess.Popen(
            [str(BINARY), "--config", str(config), "project", "run",
             "tty-review-requests", "--input", str(source), "--step", "review"],
            stdin=slave, stderr=slave, stdout=subprocess.PIPE,
            env={**env, "TERM": "xterm", "NO_COLOR": "1"}, start_new_session=True,
        )
        os.close(slave)
        slave = None
        screen = pty_until(master, "Current request:", timeout=20)
        assert "0/1 requests completed" in screen
        assert "validated replies/s" not in screen
        pty_until(master, "completed successfully", timeout=20)
        stdout, _ = child.communicate(timeout=5)
        assert child.returncode == 0, stdout
        timing = invoke(env, config, "project.plan",
                        {"project": "tty-review-requests"})["plan"]["stages"]["review"]["review_timing"]
        assert len(timing["requests"]) == 1
        assert timing["requests"][0]["succeeded"] is True
        assert timing["requests"][0]["elapsed_seconds"] >= 2
    finally:
        if slave is not None:
            os.close(slave)
        os.close(master)
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.communicate(timeout=5)


@pytest.mark.parametrize("form", ["json", "fenced", "crlf", "mixed", "multiple", "schema", "indices"])
def test_resume_validates_saved_review_wrappers_without_provider_call(installation, form):
    root, env, layout = installation
    config = controlled_adapters(root, layout, llm=True)
    invoke(env, config, "workflow.step", {
        "project": "saved-review-wrapper", "step": "asr:primeline",
        "input": str(synthetic_audio(root)),
    })
    project = Path(layout["projects"]) / "saved-review-wrapper"
    asr = project / "primeline/00000.json"
    previous_asr = (asr.read_bytes(), asr.stat().st_mtime_ns)
    reviews = project / "reviews"
    reviews.mkdir(exist_ok=True)
    saved = reviews / "00000.json"
    body = json.dumps({"segments": [
        {"index": 999 if form == "indices" else 0, "text": "Saved review",
         "language": "de", "gap": False},
    ]})
    if form == "schema":
        body = '{"segments":null}'
    if form in ("fenced", "schema", "indices"):
        body = "```json\n" + body + "\n```"
    elif form == "crlf":
        body = "```json\r\n" + body + "\r\n```"
    elif form == "mixed":
        body = "Explanation\n```json\n" + body + "\n```"
    elif form == "multiple":
        body = "```json\n" + body + "\n```\n```json\n" + body + "\n```"
    original = body.encode()
    saved.write_bytes(original)
    (root / "review.py").write_text("raise AssertionError('cached review must not call provider')\n")
    response, code = request(env, "workflow.resume",
                             {"project": "saved-review-wrapper"}, config)
    assert (asr.read_bytes(), asr.stat().st_mtime_ns) == previous_asr
    if form in ("json", "fenced", "crlf"):
        assert code == 0, response
        assert response["result"]["outcome"] == "complete"
        assert json.loads(saved.read_bytes())["segments"][0]["text"] == "Saved review"
        assert json.loads((project / "synthetic.json").read_bytes())["segments"][0]["text"] == "Saved review"
        if form != "json":
            originals = list(reviews.glob("*.response-*.txt"))
            assert len(originals) == 1
            assert originals[0].read_bytes() == original
            assert originals[0].stat().st_mode & 0o777 == 0o600
    else:
        assert code != 0 or response["result"]["outcome"] != "complete"
        assert saved.read_bytes() == original
        assert not (project / "synthetic.txt").exists()


def test_graph_extension_events_reconnect_without_losing_old_attempts(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    invoke(env, config, "workflow.step",
           {"project": "extended", "step": "asr:primeline", "input": str(synthetic_audio(root))})
    before = invoke(env, config, "project.plan", {"project": "extended"})["plan"]
    previous = invoke(env, config, "project.events",
                      {"project": "extended", "after": 0, "limit": 500})["next_after"]
    dependency = next(id for id, attempt in before["attempts"].items()
                      if attempt["step"] == "asr:primeline")
    check = control_request(before["revision"], "add-synthetic-check", {
        "action": "add_check", "step": "asr:primeline",
        "dependencies": [dependency], "fragments": [],
    })
    preview = invoke(env, config, "workflow.control_preview",
                     {"project": "extended", "request": check})["preview"]
    assert preview["affected_steps"] == ["asr:primeline"]
    invoke(env, config, "workflow.control", {"project": "extended", "request": check})
    invoke(env, config, "workflow.step", {"project": "extended", "step": "chunks"})
    after = invoke(env, config, "project.plan", {"project": "extended"})["plan"]
    assert set(before["attempts"]).issubset(after["attempts"])
    assert any(attempt["kind"] == "check" and
               dependency in attempt["dependencies"] for attempt in after["attempts"].values())
    page = invoke(env, config, "project.events",
                  {"project": "extended", "after": previous, "limit": 500})
    sequences = [event["sequence"] for event in page["events"]]
    assert page["after"] == previous and page["next_after"] == sequences[-1]
    assert sequences == sorted(set(sequences))
    assert all(number > previous for number in sequences)
    assert {"control_queued", "check_planned", "control_applied"}.issubset(
        {event["kind"] for event in page["events"]})
    check = next(attempt for attempt in after["attempts"].values() if attempt["kind"] == "check")
    assert check["status"] == "ready"
    assert len(check["done"]) == 1
    assert invoke(env, config, "project.events",
                  {"project": "extended", "after": sequences[-1], "limit": 500})["events"] == []


@pytest.mark.parametrize("cached_json", [False, True])
def test_asr_fresh_result_discards_orphan_tdt_but_cached_pair_survives(installation, cached_json):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    name = "cached-pair" if cached_json else "orphan-companion"
    invoke(env, config, "workflow.step", {
        "project": name, "step": "chunks", "input": str(synthetic_audio(root)),
    })
    project = Path(layout["projects"]) / name
    role = project / "primeline"
    role.mkdir(exist_ok=True)
    companion = role / "00000.json.alignment.json"
    companion_bytes = json.dumps({
        "source_text_sha256": hashlib.sha256("Gespeicherter Text".encode()).hexdigest(),
        "test_tag": "existing companion",
    }).encode()
    companion.write_bytes(companion_bytes)
    if cached_json:
        (role / "00000.json").write_text(json.dumps({
            "text": "Gespeicherter Text", "language": "de", "segments": [],
        }))
    invoke(env, config, "workflow.step", {"project": name, "step": "asr:primeline"})
    plan = invoke(env, config, "project.plan", {"project": name})["plan"]
    artifact = plan["attempts"][plan["stages"]["asr:primeline"]["selected_attempt"]]["artifact"]
    frozen = Path(artifact["path"]) / "primeline/00000.json.alignment.json"
    version = json.loads((Path(artifact["path"]) / ".asr-version.json").read_text())
    if cached_json:
        assert companion.read_bytes() == frozen.read_bytes() == companion_bytes
        assert version["fragments"]["0"]["alignment_sha256"] == hashlib.sha256(companion.read_bytes()).hexdigest()
        assert records(root, "asr-starts.jsonl") == []
        assert json.loads((role / "00000.json").read_text())["text"] == "Gespeicherter Text"
    else:
        assert not companion.exists() and not frozen.exists()
        assert version["fragments"]["0"]["alignment_sha256"] is None
        assert len(records(root, "asr-starts.jsonl")) == 1
        assert json.loads((role / "00000.json").read_text())["text"] == "Guten Tag primeline"


def test_checks_reuse_historical_version_and_materialize_only_mixed_json_subset(installation):
    root, env, layout = installation
    config = controlled_adapters(root, layout)
    name = "scoped-version-checks"
    invoke(env, config, "workflow.step", {
        "project": name, "step": "asr:primeline", "input": str(synthetic_audio(root, 30)),
    })
    project = Path(layout["projects"]) / name
    initial = invoke(env, config, "project.plan", {"project": name})["plan"]
    original_id = initial["stages"]["asr:primeline"]["selected_attempt"]
    original = Path(initial["attempts"][original_id]["artifact"]["path"])
    original_json = original / "primeline/00001.json"
    original_bytes = original_json.read_bytes()
    original_stat = original_json.stat()
    assert not (original / "primeline/stderr.log").exists()
    assert len(initial["stages"]["asr:primeline"]["units"]) >= 2
    (root / "asr-text").write_text("Neuer Text nach erneutem Lauf")
    invoke(env, config, "workflow.control", {"project": name, "request": control_request(
        initial["revision"], "change-fragment-one", {
            "action": "retry", "step": "asr:primeline", "fragments": [1], "parameters": {},
        },
    )})
    invoke(env, config, "workflow.step", {"project": name, "step": "asr:primeline"})
    retried = invoke(env, config, "project.plan", {"project": name})["plan"]
    retry_id = retried["stages"]["asr:primeline"]["selected_attempt"]
    assert retry_id != original_id
    assert json.loads((project / "primeline/00001.json").read_text())["text"] == "Neuer Text nach erneutem Lauf"
    invoke(env, config, "workflow.control", {"project": name, "request": control_request(
        retried["revision"], "check-original-subset", {
            "action": "add_check", "step": "asr:primeline", "dependencies": [original_id], "fragments": [1],
        },
    )})
    invoke(env, config, "workflow.step", {"project": name, "step": "asr:primeline"})
    checked = invoke(env, config, "project.plan", {"project": name})["plan"]
    original_check = next(attempt for attempt in checked["attempts"].values()
                          if attempt["kind"] == "check" and attempt["dependencies"] == [original_id])
    report = json.loads(Path(original_check["artifact"]["path"]).read_text())
    assert original_check["status"] == "ready" and original_check["done"] == [1]
    assert [window["index"] for window in report["windows"]] == [1]
    assert report["sources"]["primeline/00001.json"] == hashlib.sha256(original_bytes).hexdigest()
    assert "primeline/00000.json" not in report["sources"]
    assert not (project / ".execution/check-inputs").exists()
    assert original_json.read_bytes() == original_bytes
    assert original_json.stat().st_ino == original_stat.st_ino
    assert original_json.stat().st_mtime_ns == original_stat.st_mtime_ns
    invoke(env, config, "workflow.control", {"project": name, "request": control_request(
        checked["revision"], "check-mixed-subset", {
            "action": "add_check", "step": "asr:primeline", "dependencies": [retry_id], "fragments": [0, 1],
        },
    )})
    invoke(env, config, "workflow.step", {"project": name, "step": "asr:primeline"})
    mixed_plan = invoke(env, config, "project.plan", {"project": name})["plan"]
    mixed = next(attempt for attempt in mixed_plan["attempts"].values()
                 if attempt["kind"] == "check" and attempt["dependencies"] == [retry_id])
    role_views = list((project / ".execution/check-inputs" / mixed["id"]).glob("*/primeline"))
    assert len(role_views) == 1
    assert sorted(path.name for path in role_views[0].iterdir()) == ["00000.json", "00001.json"]
    assert json.loads((role_views[0] / "00000.json").read_text())["text"] == "Guten Tag primeline"
    assert json.loads((role_views[0] / "00001.json").read_text())["text"] == "Neuer Text nach erneutem Lauf"
    mixed_report = json.loads(Path(mixed["artifact"]["path"]).read_text())
    assert mixed["status"] == "ready" and mixed["done"] == [0, 1]
    assert [window["index"] for window in mixed_report["windows"]] == [0, 1]
    assert mixed_plan["stages"]["asr:primeline"]["selected_attempt"] == retry_id
    assert original_json.read_bytes() == original_bytes
