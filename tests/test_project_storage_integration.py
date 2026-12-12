"""Real CLI/API storage lifecycle, isolated local adapters and no paid provider."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

from test_api_integration import BINARY, audio, installation, mock_config, request


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pcm_hash(path):
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-c:a", "pcm_s16le", "-f", "hash", "-hash", "sha256", "-"],
        text=True, capture_output=True, check=True, timeout=30,
    )
    return result.stdout.strip()


def default_storage(config):
    # The shared fixtures deliberately retain checkpoints for retry tests.
    config.write_text(config.read_text().replace("[storage]\nkeep_working_data=true\n", ""))


def archive_members(project):
    with tarfile.open(project / "diagnostics.tar.gz", "r:gz") as archive:
        return {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}


@pytest.mark.parametrize("stem", ["Запись 1.v2", "workflow", "storage-archive", "."])
def test_default_finalization_keeps_names_paid_data_audio_and_readonly_resume(installation, stem):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("primeline",))
    default_storage(config)
    source = audio(root)
    original = root / (stem + ".mp3")
    source.rename(original)
    input_hash = sha(original)
    response, code = request(env, "workflow.step", {
        "project": "archive", "input": str(original), "step": "review", "no_quality": True,
    }, config)
    assert code == 0, response
    project = Path(layout["projects"]) / "archive"
    assert not (project / ".storage-archive/manifest.json").exists()
    source_bytes = (project / "primeline/00000.json").read_bytes()
    paid = {str(p.relative_to(project)): p.read_bytes() for p in (project / "reviews").rglob("*")
            if p.is_file()}
    assert paid
    (project / "my-notes.txt").write_bytes(b"User notes must survive compaction.")
    response, code = request(env, "workflow.step", {
        "project": "archive", "step": "export", "no_quality": True,
    }, config)
    assert code == 0, response
    assert response["result"]["storage"]["compacted"] is True
    outputs = response["result"]["exports"]
    directory = project / "exports" if stem.lower() == "workflow" else project
    assert outputs == {"txt": str(directory / (stem + ".txt")),
                       "json": str(directory / (stem + ".json"))}
    output_hashes = {key: sha(Path(value)) for key, value in outputs.items()}
    retained_audio = list(project.rglob("*.mp3"))
    assert len(retained_audio) == 1 and sha(retained_audio[0]) == input_hash
    assert not (project / "audio.wav").exists()
    assert not (project / "clips").exists()
    assert not (project / "primeline").exists()
    assert not (project / "reviews").exists()
    assert (project / "my-notes.txt").read_bytes() == b"User notes must survive compaction."
    members = archive_members(project)
    assert members["primeline/00000.json"] == source_bytes
    for name, content in paid.items():
        assert members[name] == content
    original.unlink()
    for name in ("asr.py", "dia.py", "review.py"):
        (root / name).unlink()
    response, code = request(env, "workflow.resume", {"project": "archive", "no_quality": True}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert {key: sha(Path(value)) for key, value in outputs.items()} == output_hashes
    response, code = request(env, "project.status", {"project": "archive"}, config)
    assert code == 0 and response["result"]["storage"]["compacted"] is True, response
    response, code = request(env, "project.plan", {"project": "archive"}, config)
    assert code == 0 and response["result"]["plan"]["stages"]["export"]["status"] == "ready", response


def test_fresh_full_workflow_compacts_automatically(installation):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("primeline",))
    default_storage(config)
    response, code = request(env, "workflow.start", {
        "project": "fresh", "input": str(audio(root)),
    }, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "fresh"
    assert response["result"]["storage"]["compacted"] is True
    assert (project / ".quality/report.json").is_file()
    assert not (project / "audio.wav").exists()
    response, code = request(env, "project.compact", {"project": "fresh"}, config)
    assert code == 0 and response["result"]["storage"]["already_compacted"] is True, response
    from test_execution_integration import control_request

    before = sha(project / ".execution/state.json")
    snapshot = json.loads((project / ".execution/state.json").read_text())["snapshot"]
    control = control_request(snapshot["revision"], "archived-skip", {"action": "skip", "step": "review"}, confirmed=True)
    for method in ("workflow.control_preview", "workflow.control"):
        response, code = request(env, method, {"project": "fresh", "request": control}, config)
        assert code == 1 and response["error"]["code"] == "control_rejected", response
    assert sha(project / ".execution/state.json") == before
    quality_hash = sha(project / ".quality/report.json")
    response, code = request(env, "project.check_quality", {"project": "fresh"}, config)
    assert code == 1 and "compacted" in response["error"]["message"], response
    assert sha(project / ".quality/report.json") == quality_hash
    response, code = request(env, "project.quality_report", {"project": "fresh"}, config)
    assert code == 0, response


def test_incomplete_projects_remain_resumable_and_refuse_compaction(installation):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("primeline",), llm=False)
    default_storage(config)
    response, code = request(env, "workflow.start", {
        "project": "pending", "input": str(audio(root)), "no_quality": True,
    }, config)
    assert response["result"]["outcome"] == "pending_review", response
    project = Path(layout["projects"]) / "pending"
    before = {str(p.relative_to(project)): sha(p) for p in project.rglob("*") if p.is_file()}
    response, code = request(env, "project.compact", {"project": "pending"}, config)
    assert code == 1 and response["error"]["code"] == "compaction_failed", response
    after = {str(p.relative_to(project)): sha(p) for p in project.rglob("*") if p.is_file()}
    assert before == after
    assert (project / "audio.wav").is_file() and (project / "primeline/00000.json").is_file()
    config.write_text(config.read_text().replace("enabled=false", "enabled=true"))
    (root / "asr.py").unlink()
    response, code = request(env, "workflow.resume", {"project": "pending", "no_quality": True}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert not (project / "audio.wav").exists()


def test_explicit_cli_compaction_recovers_missing_original_losslessly(installation):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("primeline",))
    source = audio(root)
    response, code = request(env, "workflow.start", {
        "project": "legacy", "input": str(source), "no_quality": True,
    }, config)
    assert code == 0, response
    project = Path(layout["projects"]) / "legacy"
    expected_pcm = pcm_hash(project / "audio.wav")
    outputs = response["result"]["exports"]
    expected_outputs = {key: sha(Path(value)) for key, value in outputs.items()}
    source.unlink()
    result = subprocess.run([str(BINARY), "--config", str(config), "project", "compact", "legacy"],
                            env=env, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["already_compacted"] is False
    flacs = list(project.rglob("*.flac"))
    assert len(flacs) == 1 and pcm_hash(flacs[0]) == expected_pcm
    assert not (project / "audio.wav").exists()
    assert {key: sha(Path(value)) for key, value in outputs.items()} == expected_outputs
    Path(outputs["txt"]).write_text("User changed the retained transcript.")
    response, code = request(env, "project.compact", {"project": "legacy"}, config)
    assert code == 1 and response["error"]["code"] == "compaction_failed", response
    assert Path(outputs["txt"]).read_text() == "User changed the retained transcript."


def test_aligned_conversation_archive_retains_source_linked_export(installation):
    from test_conversation_review_integration import conversation_config

    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="phrase")
    default_storage(config)
    response, code = request(env, "workflow.start", {
        "project": "conversation-archive", "input": str(source), "language": "de", "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "conversation-archive"
    exported = json.loads(Path(response["result"]["exports"]["json"]).read_text())
    assert exported["review_contract"] == "conversation-v2"
    assert exported["reviewed"]["turns"][0]["text"] == "Ich bedaure die Ausgaben."
    assert [i for turn in exported["reviewed"]["turns"] for i in turn["source_ids"]] == [
        scope["index"] for scope in exported["scopes"]]
    assert not (project / "alignments").exists() and not (project / "alignment.json").exists()
    members = archive_members(project)
    assert any(name.startswith("reviews/") and ".response-" in name for name in members)
    assert response["result"]["storage"]["compacted"] is True


def test_incomplete_paid_reply_never_compacts_until_review_rerun_recovers(installation):
    from test_api_integration import invocations
    from test_conversation_review_integration import conversation_config, exhaust_review_retry_budget, raw_replies

    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="partial")
    default_storage(config)
    project = Path(layout["projects"]) / "partial-review"
    exhaust_review_retry_budget(env, config, source, project)
    response, code = request(env, "workflow.resume", {
        "project": project.name, "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["outcome"] == "pending_review", response
    assert not (project / ".storage-archive/manifest.json").exists()
    assert not (project / "diagnostics.tar.gz").exists()
    assert not (project / (source.stem + ".txt")).exists()
    assert not (project / (source.stem + ".json")).exists()
    assert (project / "audio.wav").is_file()
    asr = invocations(root, "asr-invocations.jsonl")
    raw = raw_replies(project)
    assert raw
    before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}
    response, code = request(env, "project.compact", {"project": project.name}, config)
    assert code == 1 and response["error"]["code"] == "compaction_failed", response
    assert all(path.read_bytes() == data for path, data in before.items())
    (root / "review-mode").write_text("echo")
    response, code = request(env, "workflow.rerun", {
        "project": project.name, "step": "review", "no_quality": True,
    }, config)
    assert code == 0, response
    assert len(invocations(root, "review-prompts.jsonl")) == 2
    assert invocations(root, "asr-invocations.jsonl") == asr
    response, code = request(env, "workflow.resume", {
        "project": project.name, "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert response["result"]["storage"]["compacted"] is True
    members = archive_members(project)
    assert all(data in members.values() for data in raw.values())
    assert invocations(root, "asr-invocations.jsonl") == asr


@pytest.mark.parametrize("method", ["workflow.resume", "workflow.rerun"])
def test_compacted_schema4_incomplete_review_restores_cached_stages_and_retries(installation, method):
    import io

    from test_api_integration import invocations
    from test_conversation_review_integration import whole_file_dialogue_config

    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout)
    default_storage(config)
    response, code = request(env, "workflow.start", {
        "project": "old-partial-archive", "input": str(source), "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["storage"]["compacted"] is True, response
    project = Path(layout["projects"]) / "old-partial-archive"
    outputs = response["result"]["exports"]
    exported_path = Path(outputs["json"])
    exported = json.loads(exported_path.read_text())
    assert exported["schema_version"] == 4 and len(exported["reviewed"]["turns"]) > 1
    partial = {"schema_version": 2, "turns": exported["reviewed"]["turns"][:1]}
    supplied = {scope["index"] for scope in exported["scopes"]}
    partial["turns"][0]["source_ids"] = []
    assert {i for turn in partial["turns"] for i in turn["source_ids"]} < supplied
    exported["reviewed"] = partial
    exported["turns"] = exported["turns"][:1]
    exported["turns"][0]["source_ids"] = []
    exported_path.write_text(json.dumps(exported, ensure_ascii=False))
    Path(outputs["txt"]).write_text(partial["turns"][0]["text"] + "\n")
    # Build a self-contained historically finalized partial project: both the
    # retained export and archived paid checkpoint omit the same source IDs.
    members = archive_members(project)
    for name in list(members):
        if name.endswith("reviews/conversation-transport.json"):
            state = json.loads(members[name])
            state.update(accepted=partial, processed=sorted(supplied), pending=None)
            members[name] = json.dumps(state, ensure_ascii=False).encode()
        elif "/reviews/" in "/" + name and (".response-" in name or name.endswith(".partial.json")):
            members[name] = json.dumps(partial, ensure_ascii=False).encode()
    review_hash = hashlib.sha256()
    for name in sorted(name for name in members if name.startswith("reviews/")):
        review_hash.update(name.encode())
        review_hash.update(hashlib.sha256(members[name]).hexdigest().encode())
    workflow = json.loads(members["workflow.json"])
    workflow["stages"]["review"]["output_sha256"] = review_hash.hexdigest()
    export_hash = hashlib.sha256()
    for key in ("txt", "json"):
        path = Path(outputs[key])
        export_hash.update(path.relative_to(project).as_posix().encode())
        export_hash.update(sha(path).encode())
    workflow["stages"]["export"]["output_sha256"] = export_hash.hexdigest()
    members["workflow.json"] = json.dumps(workflow, ensure_ascii=False).encode()
    (project / "workflow.json").write_bytes(members["workflow.json"])
    members["index.json"] = json.dumps({
        "schema_version": 1,
        "members_sha256": {name: hashlib.sha256(data).hexdigest()
                           for name, data in members.items() if name != "index.json"},
    }).encode()
    diagnostics = project / "diagnostics.tar.gz"
    with tarfile.open(diagnostics, "w:gz") as archive:
        for name, data in members.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o600
            archive.addfile(entry, io.BytesIO(data))
    (project / ".storage-archive/diagnostics.sha256").write_text(sha(diagnostics))
    marker_path = project / ".storage-archive/manifest.json"
    marker = json.loads(marker_path.read_text())
    for entry in marker["contents"]["members"]:
        data = members[entry["path"]]
        entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    for group in ("retained", "remove_files"):
        for entry in marker["contents"][group]:
            if entry["path"] in members:
                data = members[entry["path"]]
                entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            path = project / entry["path"]
            if path.is_file():
                entry.update(bytes=path.stat().st_size, sha256=sha(path))
    marker["contents"]["diagnostics"].update(bytes=diagnostics.stat().st_size, sha256=sha(diagnostics))
    marker["contents_sha256"] = hashlib.sha256(json.dumps(
        marker["contents"], ensure_ascii=False, separators=(",", ":"),
    ).encode()).hexdigest()
    marker_path.write_text(json.dumps(marker, ensure_ascii=False))
    old_diagnostics, old_marker = diagnostics.read_bytes(), marker_path.read_bytes()
    calls = {name: invocations(root, name) for name in (
        "asr-invocations.jsonl", "dia-invocations.jsonl", "review-prompts.jsonl",
    )}
    params = {"project": "old-partial-archive", "no_quality": True}
    if method == "workflow.rerun":
        params["step"] = "review"
    response, code = request(env, method, params, config)
    assert code == 0, response
    response, code = request(env, "workflow.resume", {
        "project": "old-partial-archive", "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "asr-invocations.jsonl") == calls["asr-invocations.jsonl"]
    assert invocations(root, "dia-invocations.jsonl") == calls["dia-invocations.jsonl"]
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == len(calls["review-prompts.jsonl"]) + 1
    assert prompts[-1]["sources"] == prompts[0]["sources"]
    complete = json.loads(Path(response["result"]["exports"]["json"]).read_text())
    assert {i for turn in complete["reviewed"]["turns"] for i in turn["source_ids"]} == supplied
    assert any(path.read_bytes() == old_diagnostics for path in project.rglob("*.tar.gz"))
    restored = list((project / ".storage-archive").glob("restored-*"))
    assert any(path.read_bytes() == old_marker
               for directory in restored for path in directory.rglob("manifest.json"))
    assert any(path.read_bytes() == json.dumps(exported, ensure_ascii=False).encode()
               for directory in restored for path in directory.rglob(exported_path.name))
    assert Path(response["result"]["exports"]["txt"]).name == source.stem + ".txt"


def test_archived_resume_rejects_explicit_asr_selection_change(installation):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("primeline", "flix"))
    default_storage(config)
    response, code = request(env, "workflow.start", {
        "project": "selected-archive", "input": str(audio(root)), "asr": ["primeline"], "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["storage"]["compacted"] is True, response
    exported = Path(response["result"]["exports"]["json"])
    before = sha(exported)
    response, code = request(env, "workflow.resume", {
        "project": "selected-archive", "asr": ["flix"], "no_quality": True,
    }, config)
    assert code == 1 and "ASR selection cannot change" in response["error"]["message"], response
    assert sha(exported) == before


def test_whole_file_auto_compaction_preserves_sources_and_paid_checkpoints_without_chunk_artifacts(installation):
    from test_api_integration import invocations
    from test_conversation_review_integration import whole_file_dialogue_config

    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout)
    default_storage(config)
    input_hash = sha(source)
    response, code = request(env, "workflow.start", {
        "project": "whole-archive", "input": str(source), "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["storage"]["compacted"] is True, response
    project = Path(layout["projects"]) / "whole-archive"
    outputs = response["result"]["exports"]
    assert Path(outputs["txt"]).name == source.stem + ".txt"
    assert Path(outputs["json"]).name == source.stem + ".json"
    exported = json.loads(Path(outputs["json"]).read_text())
    assert exported["source_sha256"] == input_hash
    hashes = {key: sha(Path(path)) for key, path in outputs.items()}
    members = archive_members(project)
    assert "primeline/00000.json" in members
    assert "primeline/00000.json.alignment.json" in members
    assert "reviews/conversation-transport.json" in members
    assert any(name.startswith("reviews/") and ".response-" in name for name in members)
    assert "chunks.json" not in members and "processing-layout.json" not in members
    assert not any(name.startswith("clips/") for name in members)
    workflow = json.loads(members["workflow.json"])
    assert "chunks" not in workflow["stages"]
    assert workflow["export_stem"] == source.stem
    retained = list(project.rglob("*.mp3"))
    assert len(retained) == 1 and sha(retained[0]) == input_hash
    calls = {name: invocations(root, name) for name in (
        "asr-invocations.jsonl", "dia-invocations.jsonl", "review-prompts.jsonl",
    )}
    assert all(len(rows) == 1 for rows in calls.values())
    assert Path(calls["asr-invocations.jsonl"][0]["input"]) == project / "audio.wav"
    for method in ("workflow.resume", "project.plan"):
        response, code = request(env, method, {"project": "whole-archive", "no_quality": True}
                                 if method == "workflow.resume" else {"project": "whole-archive"}, config)
        assert code == 0, response
        if method == "project.plan":
            assert "chunks" not in response["result"]["plan"]["stages"]
    assert {key: sha(Path(path)) for key, path in outputs.items()} == hashes
    assert {name: invocations(root, name) for name in calls} == calls
    assert archive_members(project) == members
