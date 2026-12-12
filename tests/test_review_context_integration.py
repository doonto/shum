"""Compact review transport through the real binary, using only local mocks."""
import json
from pathlib import Path

import pytest

from test_api_integration import audio, installation, invocations, mock_config, request


@pytest.mark.parametrize("count", [1, 2, 5])
def test_compact_review_context_and_cached_resume(installation, count):
    root, env, layout = installation
    roles = tuple(f"source{i}" for i in range(count))
    config = mock_config(root, layout, roles=roles)
    response, code = request(env, "workflow.start", {
        "project": "compact", "input": str(audio(root)), "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    prompts = invocations(root, "review-prompts.jsonl")
    assert prompts
    for prompt in prompts:
        assert set(prompt) == {"instruction", "review_rules", "intervals"}
        for interval in prompt["intervals"]:
            assert set(interval) == {"index", "hypotheses", "review_flags"}
            assert len(interval["hypotheses"]) == count
            assert {h["source"] for h in interval["hypotheses"]} == set(roles)
            for hypothesis in interval["hypotheses"]:
                assert set(hypothesis) == {"source", "language", "text"}
                assert hypothesis["text"] == "Guten Tag " + hypothesis["source"]
    project = Path(layout["projects"]) / "compact"
    snapshot = json.loads((project / ".execution/state.json").read_text())["snapshot"]
    timing = snapshot["stages"]["review"]["review_timing"]
    assert len(timing["requests"]) == len(prompts)
    for completed, prompt in zip(timing["requests"], prompts):
        assert completed["succeeded"] is True
        assert completed["elapsed_seconds"] >= 0
        assert completed["plan"]["fragments"] == [i["index"] for i in prompt["intervals"]]
        assert completed["plan"]["input_bytes"] == len(json.dumps(
            prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode())
    saved = {path.name: path.read_bytes() for path in (project / "reviews").glob("*.json")}
    assert saved
    response, code = request(env, "workflow.resume", {"project": "compact"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert {path.name: path.read_bytes() for path in (project / "reviews").glob("*.json")} == saved
    resumed = json.loads((project / ".execution/state.json").read_text())["snapshot"]
    assert resumed["stages"]["review"].get("review_timing") is None
    assert resumed["review_requests"] == snapshot["review_requests"]


@pytest.mark.parametrize("failure", ["provider", "json", "indices"])
def test_review_request_failure_timing_and_explicit_resume(installation, failure):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("native",))
    script = root / "review.py"
    original = script.read_text()
    if failure == "provider":
        broken = original + "\nraise SystemExit(23)\n"
    elif failure == "json":
        broken = original + "\npathlib.Path(sys.argv[1]).write_text('not JSON')\n"
    else:
        broken = original.replace("'index':s['index']", "'index':s['index']+1")
    script.write_text(broken)
    response, code = request(env, "workflow.start", {
        "project": "retry", "input": str(audio(root)), "no_quality": True,
    }, config)
    assert response["result"]["outcome"] == "pending_review", response
    project = Path(layout["projects"]) / "retry"
    before = json.loads((project / ".execution/state.json").read_text())["snapshot"]
    timing = before["stages"]["review"]["review_timing"]
    assert len(timing["requests"]) == 1
    failed = timing["requests"][0]
    assert failed["succeeded"] is False
    assert failed["elapsed_seconds"] >= 0
    assert not (project / "reviews/00000.json").exists()
    assert list((project / "reviews").glob("*.response-*.txt"))
    script.write_text(original)
    response, code = request(env, "workflow.resume", {"project": "retry"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    after = json.loads((project / ".execution/state.json").read_text())["snapshot"]
    retried = after["stages"]["review"]["review_timing"]
    assert retried["attempt"] != timing["attempt"]
    assert len(retried["requests"]) == 1
    assert retried["requests"][0]["succeeded"] is True
    assert len(invocations(root, "review-prompts.jsonl")) == 2
