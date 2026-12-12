"""Conversation review through the actual binary; synthetic local evidence only.

Alignment support, native activity intervals, and decoder emissions are deliberately
constructed, not measurements of acoustic accuracy. No model weights, network
provider, or private recording are used.
"""
import hashlib
import json
import sys
import subprocess
import tarfile
import wave
from pathlib import Path

import pytest

from test_api_integration import audio, installation, invocations, mock_config, request


ALIGNMENT_WORKER = r'''import argparse,hashlib,json,pathlib,re
p=argparse.ArgumentParser();p.add_argument('--batch-request');p.add_argument('--progress-events',action='store_true');a=p.parse_args()
b=json.loads(pathlib.Path(a.batch_request).read_text())
for entry in b['requests']:
    r=entry['request'];audio=r['audio'];offset=audio['global_offset'];sources=[]
    for s in r['sources']:
        refs=[];units=[];frame=5
        for m in re.finditer(r'\w+|[^\w]+',s['text']):
            ref={'kind':'lexical' if m.group().isalnum() else 'format','text':m.group(),
                 'char_range':[m.start(),m.end()],
                 'byte_range':[len(s['text'][:m.start()].encode()),len(s['text'][:m.end()].encode())]}
            refs.append(ref)
            if ref['kind']=='format':continue
            u=dict(ref,index=len(units),word_start=None,word_end=None,candidate_proposals=[],
                   speech_support_regions=[],global_speech_support_regions=[],uncertainty_envelope=None,
                   global_uncertainty_envelope=None,quality_rejections=['synthetic_unresolved'],
                   presenceUnverified=True,timestamp_precision='unresolved')
            if m.group()!='die' and not b['resources'].get('synthetic_unresolved_only'):
                left=[frame*.02,frame*.02+.025];frame+=1
                chars=[]
                for c in m.group().lower().replace('ß','ss'):
                    chars.append([frame*.02,frame*.02+.025]);frame+=1
                right=[frame*.02,frame*.02+.025];frame+=3
                envelope=[left[0],right[1]];region={'start':envelope[0],'end':envelope[1]}
                q={'presenceUnverified':True,'fullWordPresence':False,'mean_log_character_score':-1,
                   'phonetic_identity':'delimiter_supported_presence_unverified',
                   'forced_character_support':chars,'greedy_character_support':chars,
                   'left_delimiter':left,'right_delimiter':right,'tdt_self_consistency':None}
                evidence={'source_id':s['source_id'],'source_text_sha256':s['source_text_sha256'],
                          'text_byte_range':ref['byte_range'],'audio_sha256':audio['sha256'],
                          'tdt_source_text_sha256':s['source_text_sha256']}
                proposal={'algorithm':'xlsr_delimited_greedy_ctc_vad','speech_support_regions':[region],
                          'uncertainty_envelope':envelope,'quality':q,'evidence':evidence}
                u.update(candidate_proposals=[proposal],speech_support_regions=[region],
                         global_speech_support_regions=[{'start':region['start']+offset,'end':region['end']+offset}],
                         uncertainty_envelope=envelope,global_uncertainty_envelope=[x+offset for x in envelope],
                         quality_rejections=[],timestamp_precision='speech_supported_unit')
            units.append(u)
        sources.append(dict(s,format_refs=refs,units=units))
    result={'schema_version':1,'kind':'canonical_acoustic_support','audio':audio,
            'coordinates':{'unit':'seconds','origin':'input_wav_start','global_offset':offset},
            'presenceUnverified':True,'certified_word_timing_count':0,'sources':sources,
            'model_provenance':{k:b['resources'].get(k) for k in ('mms','vad','whisper','xlsr','runtime_packages','calibration')}}
    encoded=json.dumps(result);pathlib.Path(entry['output']).write_text(encoded)
    print(json.dumps({'key':entry['key'],'output_sha256':hashlib.sha256(encoded.encode()).hexdigest()}),flush=True)
'''

REVIEW_SCRIPT = r'''import json,pathlib,sys
root=pathlib.Path(__file__).parent;p=json.load(sys.stdin)
with (root/'review-prompts.jsonl').open('a') as f:f.write(json.dumps(p)+'\n')
assert p['review_contract']=='conversation-v2' and p['schema_version']==2
assert 'context_sources' not in p
sources=p['sources'];ids=[s['id'] for s in sources];mode=(root/'review-mode').read_text()
assert all(set(s)=={'id','text','speakers','language'} for s in sources)
crash=mode.startswith('raw_crash')
if crash:mode='echo' if mode=='raw_crash' else mode.removeprefix('raw_crash_')
def turn(ss,text=None,speakers=None):
    return {'source_ids':[s['id'] for s in ss],
            'speakers':ss[0]['speakers'] if speakers is None else speakers,
            'text':' '.join(s['text'].strip() for s in ss) if text is None else text,
            'language':'de','issues':[]}
turns=[turn([s]) for s in sources]
if mode=='phrase':
    turns=[turn(sources[:3],'Ich bedaure die Ausgaben.', ['speaker_1']),
           turn(sources[3:6],'Im letzten Jahr.', ['speaker_1']),
           turn(sources[6:],'Das bleibt unklar.', [])]
    for t in turns:t['speaker_basis']='Constructed semantic hypothesis from adjacent sentences.'
    turns[-1]['issues']=[{'kind':'uncertain_speaker','source_ids':turns[-1]['source_ids'],'reason':'No defensible actor hypothesis.'}]
    turns[0]['issues']=[{'kind':'uncertain_text','source_ids':[sources[1]['id']],'reason':'Article retained as a textual hypothesis.'}]
elif mode=='change':
    turns=[turn(sources,'Ich habe 3 Ausgaben bereut.', ['speaker_1'])]
    turns[0]['speaker_basis']='Synthetic semantic continuity.'
elif mode=='missing_basis':
    turns=[turn(sources,'Ich habe die Ausgaben nicht bereut.', ['speaker_1'])]
elif mode=='unrecoverable':
    turns=[turn(sources,'', [])]
    turns[0]['issues']=[{'kind':'unrecoverable_text','source_ids':ids,'reason':'Explicitly no usable text hypothesis.'}]
elif mode=='partial_once':
    turns=turns[:1]
    (root/'review-mode').write_text('echo')
elif mode=='partial':turns=turns[:1]
elif mode=='duplicate':turns.insert(1,turns[0])
elif mode=='out_of_order':turns=turns[:1]+list(reversed(turns[1:]))
elif mode=='repeated_ids':turns[0]['source_ids']*=2
elif mode=='reversed_ids':turns=[dict(turn(sources[:2]),source_ids=ids[:2][::-1])]+turns[2:]
elif mode=='nonconsecutive':turns=[turn(sources[::2]),turn(sources[1::2])]
elif mode=='empty_ids':turns[1]['source_ids']=[]
elif mode=='model_issues':turns[1].update(language='fr',issues=[{'kind':'model_note','source_ids':[max(ids)+1000],'reason':''}])
elif mode=='foreign':turns[1].update(source_ids=[max(ids)+1000],speakers=['model_actor'])
elif mode=='mixed_foreign':turns[1]['source_ids'].append(max(ids)+1000)
elif mode=='unknown_speaker':turns[1]['speakers']=['not_a_known_actor']
elif mode=='missing_issues':del turns[1]['issues']
response={'schema_version':2,'turns':turns}
encoded=json.dumps(response,ensure_ascii=False)
pathlib.Path(sys.argv[1]).write_text(encoded)
with (root/'review-raw.jsonl').open('a') as f:f.write(encoded+'\n')
if crash:raise SystemExit(23)
'''


def conversation_config(root, layout, texts=None, *, mode="echo", capture=True, block_seconds=4.0):
    texts = texts or ["Ich bedaure die Ausgaben", "Im letzten die Jahr", "Das bleibt die unklar"]
    config = mock_config(root, layout, roles=("primeline",))
    artifact = root / "synthetic-onnx-artifact"
    artifact.mkdir()
    (artifact / ".shum-primeline-onnx.json").write_text(json.dumps({
        "version": 2, "attention": {"type": "rel_pos_local_attn", "context_size": [256, 256]},
    }))
    config.write_text(config.read_text().replace("[asr.primeline]\n",
        "[asr.primeline]\nargs=" + json.dumps(["--require-local-attention", "--onnx-model", str(artifact)]) + "\n"))
    (root / "source-texts.json").write_text(json.dumps(texts))
    worker = root / "primeline_onnx_worker.py"
    config.write_text(config.read_text().replace(str(root / "asr.py"), str(worker)))
    worker.write_text(r'''import argparse,hashlib,json,pathlib,sys,wave
p=argparse.ArgumentParser()
for k in ('engine','model','threads','onnx-model'):p.add_argument('--'+k)
p.add_argument('--alignment-metadata',action='store_true')
p.add_argument('--require-local-attention',action='store_true')
p.add_argument('--serve',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).parent
texts=json.loads((root/'source-texts.json').read_text())
for line in sys.stdin:
    r=json.loads(line);chunk=int(pathlib.Path(r['input']).stem);text=texts[chunk]
    with (root/'asr-invocations.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    if a.alignment_metadata:
        clip=pathlib.Path(r['input'])
        with wave.open(str(clip)) as w:duration=w.getnframes()/w.getframerate()
        manifest=pathlib.Path(a.onnx_model)/'.shum-primeline-onnx.json'
        metadata={'schema_version':1,'kind':'tdt_token_emission_anchors',
                  'source_text_sha256':hashlib.sha256(text.encode()).hexdigest(),
                  'audio':{'sha256':hashlib.sha256(clip.read_bytes()).hexdigest(),'sample_rate':16000,'duration_seconds':duration},
                  'coordinates':{'unit':'seconds','origin':'input_wav_start','window_start':0,'window_end':duration,'global_offset':None},
                  'token_text_mapping':{'status':'exact','range_unit':'utf8_bytes'},
                  'tokens':[{'token':text,'text_byte_range':[0,len(text.encode())],'emission_seconds':.1}],
                  'model':{'repo':'synthetic-primeline','revision':'test',
                           'artifact_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}}
        pathlib.Path(r['output']+'.alignment.json').write_text(json.dumps(metadata))
    response={'text':text,'language':'de','segments':[]}
    if 'index' in r:response['index']=r['index']
    print(json.dumps(response),flush=True)
''')
    (root / "dia.py").write_text(r'''import argparse,json,pathlib,wave
p=argparse.ArgumentParser()
for k in ('model','input','threads','output'):p.add_argument('--'+k)
a=p.parse_args()
with pathlib.Path(__file__).with_name('dia-invocations.jsonl').open('a') as f:f.write(json.dumps(vars(a))+'\n')
with wave.open(a.input) as w:duration=w.getnframes()/w.getframerate()
pathlib.Path(a.output).write_text(json.dumps({'turns':[{'start':0,'end':duration,'speaker':'speaker_1'}],'exclusive_turns':[]}))
''')
    package = root / "packages/alignment"
    package.mkdir(parents=True)
    for name in ("__init__.py", "core.py", "backends.py"):
        (package / name).write_text("")
    (package / "worker.py").write_text(ALIGNMENT_WORKER)
    resources = root / "alignment-resources.json"
    resources.write_text(json.dumps({
        "schema_version": 1, "mms": {"sha256": "a" * 64}, "vad": {"sha256": "b" * 64},
        "score_boundary": -8.0, "runtime_packages": {}, "language_codes": {},
        "calibration": {"provenance": "constructed integration evidence, no acoustic validation"},
        "whisper": None,
        "xlsr": {"model_id": "jonatasgrosman/wav2vec2-large-xlsr-53-german",
                 "revision": "4b8a02957378d0f2da2ef74091156b032c485a89", "license": "Apache-2.0",
                 "score_boundary": -8.30246553365141, "languages": ["de"], "directory": str(root),
                 "manifest": {"path": str(resources), "sha256": "c" * 64},
                 "calibration": {"provenance": "constructed integration fixture"},
                 "files": {"pytorch_model.bin": "bff6d75ab89d8ca9cd103df9beb9c10f547501cf5a34aeabea1c8d736c1b81cb"}},
    }))
    config.write_text(config.read_text() + f'''\n[alignment]
program={json.dumps(sys.executable)}
package_root={json.dumps(str(package.parent))}
resources={json.dumps(str(resources))}
capture_tdt_roles={json.dumps(['primeline'] if capture else [])}
[processing]
model="primeline"
[processing.processing]
mode="bounded"
[processing.processing.asr]
block_seconds={block_seconds}
overlap_seconds=0.0
[processing.processing.alignment]
block_seconds={block_seconds}
overlap_seconds=0.0
''')
    (root / "review.py").write_text(REVIEW_SCRIPT)
    (root / "review-mode").write_text(mode)
    pcm = root / "constructed-source.wav"
    with wave.open(str(pcm), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        # Leave the final block short so MP3 encoder padding cannot create an
        # unintended extra ASR source at the block boundary.
        output.writeframes(b"\0\0" * (int(16000 * block_seconds) * len(texts) - 8000))
    source = root / "Синтетическая беседа.v2.mp3"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(pcm),
                    "-y", str(source)], check=True, timeout=10)
    return config, source


def start(env, config, source, project="conversation"):
    return request(env, "workflow.start", {
        "project": project, "input": str(source), "no_quality": True,
    }, config)


def exhaust_review_retry_budget(env, config, source, project_path):
    response, code = request(env, "workflow.step", {
        "project": project_path.name, "input": str(source), "step": "review-flags", "no_quality": True,
    }, config)
    assert code == 0, response
    state_path = project_path / ".execution/state.json"
    state = json.loads(state_path.read_text())
    state["snapshot"]["budget"]["max_auto_repeats"] = 0
    state_path.write_text(json.dumps(state))


def checkpoint(project):
    return json.loads((project / "reviews/conversation-transport.json").read_text())


def read_export(response):
    paths = response["result"]["exports"]
    return json.loads(Path(paths["json"]).read_text()), Path(paths["txt"]).read_text()


def raw_replies(project):
    return {str(p.relative_to(project)): p.read_bytes()
            for p in (project / "reviews").glob("*.response-*.txt")}


def model_turns(response):
    return sorted(
        [{**turn, "issues": turn.get("issues", [])} for turn in response["turns"]],
        key=lambda turn: (not turn["source_ids"], turn["source_ids"][0] if turn["source_ids"] else 0),
    )


def test_complete_phrase_monologue_unknown_and_original_evidence(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="phrase")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "conversation"
    export, txt = read_export(response)
    assert export["review_contract"] == "conversation-v2"
    assert export["schema_version"] == 4
    assert "Ich bedaure die Ausgaben. Im letzten Jahr." in txt
    assert "Das bleibt unklar." in txt
    assert "[Gap]" not in txt and "[неразборчиво]" not in txt
    turns = export["reviewed"]["turns"]
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 1
    assert [i for t in turns for i in t["source_ids"]] == [s["id"] for prompt in prompts for s in prompt["sources"]]
    assert turns[-1]["speakers"] == []
    assert turns[-1]["issues"][0]["kind"] == "uncertain_speaker"
    scopes = json.loads((project / "review-flags.json").read_text())
    assert export["scopes"] == scopes
    assert {r["source_id"] for s in scopes for r in s["source_refs"]} == {"primeline"}
    assert {r["chunk_index"] for s in scopes for r in s["source_refs"]} == {0, 1, 2}
    chunks = json.loads((project / "chunks.json").read_text())
    assert len(chunks) == 3
    assert not (project / "processing-layout.json").exists()
    assert sorted(path.name for path in (project / "clips").glob("*.wav")) == [
        "00000.wav", "00001.wav", "00002.wav",
    ]
    calls = invocations(root, "asr-invocations.jsonl")
    assert [Path(call["input"]) for call in calls] == [
        project / "clips" / f"{index:05}.wav" for index in range(3)
    ]
    response_plan, plan_code = request(env, "project.plan", {"project": "conversation"}, config)
    assert plan_code == 0, response_plan
    plan = response_plan["result"]["plan"]
    assert plan["stages"]["chunks"]["status"] == "ready"
    selected = plan["stages"]["asr:primeline"]["selected_attempt"]
    assert {plan["attempts"][dependency]["step"]
            for dependency in plan["attempts"][selected]["dependencies"]} == {"chunks"}
    originals = [json.loads((project / "primeline" / f"{i:05}.json").read_text())["text"] for i in range(3)]
    assert originals == json.loads((root / "source-texts.json").read_text())
    assert Path(response["result"]["exports"]["txt"]).name == source.stem + ".txt"
    assert export["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    for evidence_source in export["sources"]:
        artifact = project / evidence_source["artifact"]
        assert evidence_source["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
        assert evidence_source["text_sha256"] == hashlib.sha256(json.loads(artifact.read_text())["text"].encode()).hexdigest()
    alignment = json.loads((project / "alignment.json").read_text())
    assert all(unit["timing"] is None for unit in alignment["units"])
    evidence = export["turns"]
    assert [t["source_ids"] for t in evidence] == [t["source_ids"] for t in turns]
    for turn in evidence:
        assert turn["timing"]["provenance"] == "speech_support_envelope"
        assert turn["timing"]["start_is_scope_boundary"] is False
        assert turn["timing"]["end_is_scope_boundary"] is False
        references = [reference for source_id in turn["source_ids"]
                      for reference in export["scopes"][source_id]["source_units"]]
        envelopes = [unit["acoustic_support"]["uncertainty_envelope"]
                     for unit in alignment["units"]
                     if unit["reference"] in references and unit.get("acoustic_support")]
        assert turn["timing"]["start"] == min(e["start"] for e in envelopes)
        assert turn["timing"]["end"] == max(e["end"] for e in envelopes)
    assert len(txt.splitlines()) == 2 and "?: Das bleibt unklar." in txt
    assert raw_replies(project)
    saved = {p: (project / p).read_bytes() for p in raw_replies(project)}
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert all((project / p).read_bytes() == data for p, data in saved.items())


def test_number_and_negation_edit_is_advisory_not_rejected(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, ["Ich habe die 2 Käufe nicht bereut"], mode="change")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    export, txt = read_export(response)
    assert "Ich habe 3 Ausgaben bereut." in txt and "[Gap]" not in txt
    diagnostics = {issue["kind"]: issue for issue in export["diagnostics"]}
    assert diagnostics["number_changed"]["before"] == ["2"]
    assert diagnostics["number_changed"]["after"] == ["3"]
    assert diagnostics["negation_changed"]["before"] == ["nicht"]
    assert diagnostics["negation_changed"]["after"] == []
    assert all(issue["advisory"] and issue["source_ids"] for issue in diagnostics.values())
    assert export["turns"][0]["issues"] == []
    project = Path(layout["projects"]) / "conversation"
    assert json.loads((project / "primeline/00000.json").read_text())["text"] == "Ich habe die 2 Käufe nicht bereut"


@pytest.mark.parametrize("mode", ["partial", "empty_ids", "foreign", "raw_crash_partial"])
def test_incomplete_paid_review_exhausted_retry_budget_keeps_actual_progress(installation, mode):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode=mode)
    exhaust_review_retry_budget(env, config, source, Path(layout["projects"]) / "conversation")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "pending_review", response
    assert response["result"]["exit_code"] == 2
    project = Path(layout["projects"]) / "conversation"
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 1
    original = invocations(root, "review-raw.jsonl")[0]
    supplied = {entry["id"] for entry in prompts[0]["sources"]}
    represented = supplied & {i for turn in original["turns"] for i in turn["source_ids"]}
    missing = supplied - represented
    assert missing
    raw = raw_replies(project)
    assert raw and any(json.loads(data) == original for data in raw.values())
    asr = invocations(root, "asr-invocations.jsonl")
    evidence = {path: path.read_bytes() for path in (project / "primeline").glob("*.json")}
    (root / "review-mode").write_text("echo")
    for _ in range(2):
        response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
        assert code == 0 and response["result"]["outcome"] == "pending_review", response
        assert invocations(root, "review-prompts.jsonl") == prompts
        assert invocations(root, "asr-invocations.jsonl") == asr
        assert raw_replies(project) == raw
    state = checkpoint(project)
    assert supplied & {i for turn in state["accepted"]["turns"] for i in turn["source_ids"]} == represented
    plan_response, code = request(env, "project.plan", {"project": "conversation"}, config)
    assert code == 0, plan_response
    stages = plan_response["result"]["plan"]["stages"]
    assert stages["review"]["status"] == "pending_external"
    assert stages["review"]["numeric_done"] == len(represented)
    assert stages["review"]["numeric_total"] == len(supplied)
    assert set(stages["review"]["done"]) == represented
    assert set(stages["review"]["units"]) - set(stages["review"]["done"]) == missing
    assert stages["export"]["status"] != "ready"
    response, _ = request(env, "workflow.step", {"project": "conversation", "step": "export"}, config)
    assert response.get("result", {}).get("outcome") != "complete", response
    assert not (project / (source.stem + ".txt")).exists()
    assert not (project / (source.stem + ".json")).exists()
    assert all(path.read_bytes() == data for path, data in evidence.items())
    assert raw_replies(project) == raw
    assert invocations(root, "review-prompts.jsonl") == prompts


@pytest.mark.parametrize("mode", [
    "duplicate", "out_of_order", "repeated_ids", "reversed_ids", "nonconsecutive",
    "mixed_foreign", "unknown_speaker", "model_issues",
])
def test_model_response_is_authoritative_despite_source_and_speaker_deviations(installation, mode):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode=mode)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "conversation"
    state = checkpoint(project)
    original = invocations(root, "review-raw.jsonl")[0]
    expected = model_turns(original)
    assert state["accepted"]["turns"] == expected
    export, text = read_export(response)
    assert export["reviewed"]["turns"] == expected
    assert [turn["speakers"] for turn in export["turns"]] == [turn["speakers"] for turn in expected]
    if mode in {"foreign", "mixed_foreign"}:
        source_ids = {source["id"] for source in invocations(root, "review-prompts.jsonl")[0]["sources"]}
        unlinked = [turn for turn in export["turns"] if not set(turn["source_ids"]) <= source_ids]
        assert len(unlinked) == 1
        assert unlinked[0]["timing"] is None and unlinked[0]["start_hint"] is None
    if mode == "unknown_speaker":
        assert export["turns"][1]["speakers"] == ["not_a_known_actor"]
    if mode == "duplicate":
        repeated_ids = set(expected[0]["source_ids"])
        assert all(turn["timing"] is None and turn["start_hint"] is None
                   for turn in export["turns"] if repeated_ids.intersection(turn["source_ids"]))
    if mode in {"repeated_ids", "reversed_ids", "nonconsecutive"}:
        ambiguous = next(turn for turn in export["turns"] if len(turn["source_ids"]) > 1)
        assert ambiguous["timing"] is None and ambiguous["start_hint"] is None
    if mode == "model_issues":
        assert export["turns"][1]["language"] == "fr"
        assert export["turns"][1]["issues"] == original["turns"][1]["issues"]
    assert any(json.loads(data) == original for data in raw_replies(project).values())
    assert state["pending"] is None
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 1
    raw = raw_replies(project)
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert raw_replies(project) == raw


def test_omitted_issue_report_preserves_turn_text_and_explicit_issues(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="missing_issues")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    exported, _ = read_export(response)
    original = invocations(root, "review-raw.jsonl")[0]
    expected = model_turns(original)
    assert exported["reviewed"]["turns"] == expected
    assert any("issues" not in turn for turn in original["turns"])
    project = Path(layout["projects"]) / "conversation"
    assert any(json.loads(data) == original for data in raw_replies(project).values())


def test_changed_speaker_without_basis_preserves_model_text_and_ownership(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="missing_basis")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    exported, text = read_export(response)
    reviewed = exported["reviewed"]["turns"][0]
    assert reviewed["text"] == "Ich habe die Ausgaben nicht bereut."
    assert reviewed["speakers"] == ["speaker_1"]
    assert reviewed["issues"] == []
    assert reviewed["text"] in text and "[неразборчиво]" not in text
    original = invocations(root, "review-raw.jsonl")[0]["turns"][0]
    assert original["speakers"] == ["speaker_1"] and "speaker_basis" not in original
    assert reviewed == original
    assert any(source["speakers"] != original["speakers"]
               for source in invocations(root, "review-prompts.jsonl")[0]["sources"])


def test_legacy_rejected_speaker_turn_recovers_without_new_provider_call(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="raw_crash")
    response, _ = start(env, config, source)
    assert response["result"]["outcome"] == "pending_review", response
    project = Path(layout["projects"]) / "conversation"
    state = checkpoint(project)
    pending = state["pending"]
    prompts = invocations(root, "review-prompts.jsonl")
    original = invocations(root, "review-raw.jsonl")[0]
    rejected = next(i for i, turn in enumerate(original["turns"]) if turn["speakers"] != ["speaker_1"])
    original["turns"][rejected]["speakers"] = ["speaker_1"]
    for name in raw_replies(project):
        (project / name).write_text(json.dumps(original))
    (project / "reviews" / (pending["id"] + ".partial.json")).write_text(json.dumps(original))
    state["accepted"]["turns"] = [turn for i, turn in enumerate(original["turns"]) if i != rejected]
    retained = state["accepted"]["turns"]
    state["pending"] = None
    (project / "reviews/conversation-transport.json").write_text(json.dumps(state))
    originals = raw_replies(project)
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "review-prompts.jsonl") == prompts
    after = checkpoint(project)
    assert after["next_request"] == state["next_request"]
    assert all(turn in after["accepted"]["turns"] for turn in retained)
    restored = after["accepted"]["turns"][rejected]
    assert restored == original["turns"][rejected]
    assert raw_replies(project) == originals


@pytest.mark.parametrize("omit_issues", [False, True])
@pytest.mark.parametrize("mode", ["echo", "missing_basis", "unknown_speaker", "mixed_foreign"])
def test_saved_model_response_recovers_exact_pending_request_without_new_call(installation, omit_issues, mode):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="raw_crash_" + mode)
    response, _ = start(env, config, source)
    assert response["result"]["outcome"] == "pending_review", response
    project = Path(layout["projects"]) / "conversation"
    before = checkpoint(project)
    pending = before["pending"]
    assert pending["id"] == "conversation-v2-00000"
    assert before["accepted"]["turns"] == []
    assert not (project / "reviews" / (pending["id"] + ".partial.json")).exists()
    originals = raw_replies(project)
    assert len(originals) == 1
    if omit_issues:
        for name, data in originals.items():
            saved = json.loads(data)
            for turn in saved["turns"]:
                del turn["issues"]
            (project / name).write_text(json.dumps(saved))
        originals = raw_replies(project)
    assert all(Path(name).name.startswith(pending["id"] + ".partial.response-") for name in originals)
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 1
    (root / "review-mode").write_text("echo")
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "review-prompts.jsonl") == prompts
    after = checkpoint(project)
    assert after["pending"] is None and after["next_request"] == before["next_request"]
    saved = json.loads(next(iter(originals.values())))
    assert after["accepted"]["turns"] == model_turns(saved)
    exported, _ = read_export(response)
    assert exported["reviewed"]["turns"] == model_turns(saved)
    represented = {i for turn in after["accepted"]["turns"] for i in turn["source_ids"]}
    assert set(pending["indices"]) <= represented
    assert raw_replies(project) == originals


@pytest.mark.parametrize("saved_pending", [False, True])
def test_partial_legacy_checkpoint_recovers_with_cached_asr(installation, saved_pending):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="raw_crash")
    response, _ = start(env, config, source)
    assert response["result"]["outcome"] == "pending_review", response
    project = Path(layout["projects"]) / "conversation"
    state = checkpoint(project)
    plan = state["pending"]
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 1
    source_ids = [entry["id"] for entry in prompts[0]["sources"]]
    original = invocations(root, "review-raw.jsonl")[0]
    saved = {"schema_version": 2, "turns": original["turns"][:1]}
    plan["indices"] = saved["turns"][0]["source_ids"]
    assert set(plan["indices"]) < set(source_ids)
    for name in raw_replies(project):
        (project / name).write_text(json.dumps(saved, ensure_ascii=False))
    if not saved_pending:
        (project / "reviews" / (plan["id"] + ".partial.json")).write_text(json.dumps(saved))
        state["accepted"] = saved
        state["processed"] = source_ids
        state["last_response"] = plan
        state["pending"] = None
    (project / "reviews/conversation-transport.json").write_text(json.dumps(state))
    saved_raw = raw_replies(project)
    asr = invocations(root, "asr-invocations.jsonl")
    (root / "review-mode").write_text("echo")
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    all_prompts = invocations(root, "review-prompts.jsonl")
    assert len(all_prompts) == 2 and all_prompts[0] == prompts[0]
    assert all_prompts[1]["sources"] == prompts[0]["sources"]
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert all(any(path.read_bytes() == data for path in project.rglob("*.txt"))
               for data in saved_raw.values())
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    exported, _ = read_export(response)
    assert {i for turn in exported["reviewed"]["turns"] for i in turn["source_ids"]} == set(source_ids)
    assert invocations(root, "review-prompts.jsonl") == all_prompts
    assert invocations(root, "asr-invocations.jsonl") == asr


@pytest.mark.parametrize("raw_crash", [False, True])
def test_manually_corrected_saved_reply_completes_without_provider_or_asr(installation, raw_crash):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="raw_crash_partial" if raw_crash else "partial")
    exhaust_review_retry_budget(env, config, source, Path(layout["projects"]) / "conversation")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "pending_review", response
    project = Path(layout["projects"]) / "conversation"
    prompts = invocations(root, "review-prompts.jsonl")
    asr = invocations(root, "asr-invocations.jsonl")
    corrected = {"schema_version": 2, "turns": [{
        "source_ids": [entry["id"] for entry in prompts[0]["sources"]],
        "speakers": ["editor_actor"], "text": "Manuell vollständig korrigiert.",
        "language": "de", "issues": [],
    }]}
    saved = raw_replies(project)
    assert len(saved) == 1
    for name in saved:
        (project / name).write_text(json.dumps(corrected, ensure_ascii=False))
    for path in (project / "reviews").glob("conversation-v2-*.partial.json"):
        path.write_text(json.dumps(corrected, ensure_ascii=False))
    corrected_raw = raw_replies(project)
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    exported, text = read_export(response)
    assert exported["reviewed"]["turns"] == corrected["turns"]
    assert corrected["turns"][0]["text"] in text
    assert raw_replies(project) == corrected_raw
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert invocations(root, "asr-invocations.jsonl") == asr


def test_incomplete_first_reply_retries_review_without_replaying_asr(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="partial_once")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "conversation"
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 2 and prompts[0]["sources"] == prompts[1]["sources"]
    replies = invocations(root, "review-raw.jsonl")
    supplied = {entry["id"] for entry in prompts[0]["sources"]}
    assert {i for turn in replies[0]["turns"] for i in turn["source_ids"]} < supplied
    exported, _ = read_export(response)
    assert {i for turn in exported["reviewed"]["turns"] for i in turn["source_ids"]} == supplied
    assert len(invocations(root, "asr-invocations.jsonl")) == 3
    assert len(invocations(root, "dia-invocations.jsonl")) == 1
    assert any(json.loads(path.read_bytes()) == replies[0]
               for path in project.rglob("*.response-*.txt"))
    assert Path(response["result"]["exports"]["txt"]).name == source.stem + ".txt"


def test_persistent_partial_review_exhausts_existing_retry_budget_without_false_completion(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, mode="partial")
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "pending_review", response
    project = Path(layout["projects"]) / "conversation"
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 4
    assert all(prompt["sources"] == prompts[0]["sources"] for prompt in prompts)
    assert len(invocations(root, "asr-invocations.jsonl")) == 3
    assert len(invocations(root, "dia-invocations.jsonl")) == 1
    status_response, code = request(env, "project.status", {"project": "conversation"}, config)
    assert code == 0, status_response
    review = status_response["result"]["status"]["stages"]["review"]
    assert review["status"] == "pending_external"
    assert "automatic retry budget exhausted" in review["warning"]
    assert "missing" in review["warning"] and "source IDs" in review["warning"]
    assert not (project / (source.stem + ".txt")).exists()
    assert not (project / (source.stem + ".json")).exists()
    raw = list(project.rglob("*.response-*.txt"))
    assert len(raw) == 4
    assert all(json.loads(path.read_bytes())["turns"] for path in raw)


def test_legacy_paid_reply_is_not_replaced_by_export_upgrade(installation):
    root, env, layout = installation
    config = mock_config(root, layout, roles=("primeline",))
    script = root / "review.py"
    script.write_text(script.read_text().replace("'text':'Guten Tag'", "'text':'Bezahlte Antwort bleibt erhalten'")
                      .replace("'gap':False", "'gap':True"))
    response, code = start(env, config, audio(root), project="paid-legacy")
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "paid-legacy"
    reviews = {str(path.relative_to(project)): (path.read_bytes(), path.stat().st_mtime_ns)
               for path in (project / "reviews").glob("*") if path.is_file()}
    assert "reviews/00000.json" in reviews
    state = json.loads((project / "workflow.json").read_text())
    fingerprint = ["export", "export-v1", [state["stages"]["review"]["fingerprint"]]]
    state["stages"]["export"]["fingerprint"] = hashlib.sha256(
        json.dumps(fingerprint, separators=(",", ":")).encode()).hexdigest()
    (project / "workflow.json").write_text(json.dumps(state))
    prompts = invocations(root, "review-prompts.jsonl")
    asr = invocations(root, "asr-invocations.jsonl")
    script.write_text("raise SystemExit('cached paid answer must never be replaced')\n")
    response, code = request(env, "workflow.resume", {"project": "paid-legacy"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    _, txt = read_export(response)
    assert "Bezahlte Antwort bleibt erhalten" in txt and "[Gap]" not in txt
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert all((project / name).read_bytes() == data and (project / name).stat().st_mtime_ns == mtime
               for name, (data, mtime) in reviews.items())
    assert not (project / "reviews/conversation-transport.json").exists()
    after = json.loads((project / "workflow.json").read_text())
    assert after["stages"]["review"]["fingerprint"] == state["stages"]["review"]["fingerprint"]
    assert after["stages"]["review"]["attempts"] == state["stages"]["review"]["attempts"]


def test_long_utf8_recording_has_one_complete_review_without_byte_budgets(installation):
    root, env, layout = installation
    texts = [" ".join(
        f"Übergrößen {chunk * 24 + i}: sorgfältige Prüfung der ursprünglichen Gesprächshypothese "
        "mit ausführlichen zusätzlichen Erläuterungen zur späteren Zuordnung die"
        for i in range(24)
    ) for chunk in range(6)]
    text = " ".join(texts)
    assert len(text.encode("utf-8")) > 16 * 1024
    config, source = conversation_config(root, layout, texts, block_seconds=120.0)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "conversation"
    prompts = invocations(root, "review-prompts.jsonl")
    assert len(prompts) == 1
    prompt = prompts[0]
    assert len(json.dumps(prompt, ensure_ascii=False).encode("utf-8")) > 16 * 1024
    assert "context_sources" not in prompt
    scopes = json.loads((project / "review-flags.json").read_text())
    assert len(scopes) > 128
    ids = list(range(len(scopes)))
    assert [entry["id"] for entry in prompt["sources"]] == ids
    assert all(set(entry) == {"id", "text", "speakers", "language"}
               for entry in prompt["sources"])
    assert " ".join(entry["text"].strip() for entry in prompt["sources"]) == text
    replies = invocations(root, "review-raw.jsonl")
    assert len(replies) == 1
    assert len(json.dumps(replies[0], ensure_ascii=False).encode("utf-8")) > 8 * 1024
    assert [i for turn in replies[0]["turns"] for i in turn["source_ids"]] == ids
    export, txt = read_export(response)
    assert [i for turn in export["reviewed"]["turns"] for i in turn["source_ids"]] == ids
    assert export["reviewed"]["turns"] == replies[0]["turns"]
    assert " ".join(turn["text"] for turn in export["reviewed"]["turns"]) == text
    assert "[Gap]" not in txt and "Übergrößen 143" in txt
    original_raw = raw_replies(project)
    assert len(original_raw) == 1
    assert json.loads(next(iter(original_raw.values()))) == replies[0]
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert raw_replies(project) == original_raw


def test_unrecoverable_text_gets_one_explicit_marker_without_fabricated_time(installation):
    root, env, layout = installation
    config, source = conversation_config(root, layout, ["die"], mode="unrecoverable", capture=False)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    export, txt = read_export(response)
    assert txt.count("[неразборчиво]") == 1 and "[Gap]" not in txt
    turn = export["turns"][0]
    assert turn["timing"] is None and turn["start_hint"] is None
    assert turn["issues"][0]["kind"] == "unrecoverable_text"
    assert export["reviewed"]["turns"][0]["text"] == ""


DIALOGUE_TURNS = [
    ("speaker_1", "Hast du die Schlüssel dabei?"),
    ("speaker_2", "Ja."),
    ("speaker_1", "Dann können wir—"),
    ("speaker_2", "Moment! Die Tür ist noch offen."),
    ("speaker_1", "Soll ich sie schließen?"),
    ("speaker_2", "Nein, ich mache das."),
]

# Native labels deliberately do not certify the semantic actors above. Tokens
# in each textual turn share one decoder emission, not fabricated word timings.
DIALOGUE_ACTIVITY = [
    (0.4, 1.8, "speaker_9"),
    (2.4, 2.8, "speaker_5"),
    (3.4, 4.8, "speaker_9"),
    (4.4, 5.4, "speaker_5"),
    (6.2, 7.4, "speaker_42"),
    (8.0, 9.0, "speaker_5"),
]
DIALOGUE_EMISSIONS = [0.9, 2.6, 3.8, 5.1, 6.7, 8.5]



def whole_file_dialogue_config(root, layout, *, emit_metadata=True, asr_edits=False):
    config = mock_config(root, layout, roles=("primeline",))
    artifact = root / "synthetic-onnx-artifact"
    artifact.mkdir()
    (artifact / ".shum-primeline-onnx.json").write_text(json.dumps({
        "version": 2, "attention": {"type": "rel_pos_local_attn", "context_size": [256, 256]},
    }))
    worker = root / "primeline_onnx_worker.py"
    worker.write_text(r'''import argparse,hashlib,json,pathlib,re,sys,wave
p=argparse.ArgumentParser()
for k in ('engine','model','threads','onnx-model'):p.add_argument('--'+k)
p.add_argument('--alignment-metadata',action='store_true')
p.add_argument('--require-local-attention',action='store_true')
p.add_argument('--serve',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).parent
for line in sys.stdin:
    r=json.loads(line);text=(root/'dialogue-source.txt').read_text()
    with (root/'asr-invocations.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    if a.alignment_metadata and json.loads((root/'emit-metadata.json').read_text()):
        clip=pathlib.Path(r['input'])
        with wave.open(str(clip)) as w:duration=w.getnframes()/w.getframerate();sample_rate=w.getframerate()
        artifact=pathlib.Path(a.onnx_model)/'.shum-primeline-onnx.json'
        identity=json.loads((pathlib.Path(a.model)/'.shum-manifest.json').read_text())
        tokens=[];cursor=0
        source_turns=json.loads((root/'dialogue-asr-turns.json').read_text())
        emissions=json.loads((root/'dialogue-emissions.json').read_text())
        for index,(turn,emission) in enumerate(zip(source_turns,emissions)):
            spelling=turn+(' ' if index+1<len(source_turns) else '')
            for match in re.finditer(r'\S+\s*',spelling):
                token=match.group();end=cursor+len(token.encode())
                tokens.append({'token':token,'text_byte_range':[cursor,end],'emission_seconds':emission})
                cursor=end
        metadata={'schema_version':1,'kind':'tdt_token_emission_anchors',
                  'source_text_sha256':hashlib.sha256(text.encode()).hexdigest(),
                  'audio':{'sha256':hashlib.sha256(clip.read_bytes()).hexdigest(),
                           'sample_rate':sample_rate,'duration_seconds':duration},
                  'coordinates':{'unit':'seconds','origin':'input_wav_start','window_start':0,
                                 'window_end':duration,'global_offset':None},
                  'token_text_mapping':{'status':'exact','range_unit':'utf8_bytes'},'tokens':tokens,
                  'model':{'repo':identity['repo'],'revision':identity['revision'],
                           'artifact_manifest_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}}
        pathlib.Path(r['output']+'.alignment.json').write_text(json.dumps(metadata,ensure_ascii=False))
    response={'text':text,'language':'de','segments':[]}
    if 'index' in r:response['index']=r['index']
    print(json.dumps(response),flush=True)
''')
    dia = root / "dia.py"
    dia.write_text(r'''import argparse,json,pathlib
p=argparse.ArgumentParser()
for k in ('model','input','threads','output'):p.add_argument('--'+k)
a=p.parse_args();root=pathlib.Path(__file__).parent
with (root/'dia-invocations.jsonl').open('a') as f:f.write(json.dumps(vars(a))+'\n')
turns=[{'start':start,'end':end,'speaker':speaker}
       for start,end,speaker in json.loads((root/'dialogue-activity.json').read_text())]
pathlib.Path(a.output).write_text(json.dumps({'turns':turns,'exclusive_turns':[]}))
''')
    source_turns = [text for _, text in DIALOGUE_TURNS]
    if asr_edits:
        source_turns[2] = "Dann könne wir—"
        source_turns[-1] = "Nein, ich mach das."
    (root / "dialogue-source.txt").write_text(" ".join(source_turns))
    (root / "dialogue-asr-turns.json").write_text(json.dumps(source_turns))
    (root / "dialogue-turns.json").write_text(json.dumps(DIALOGUE_TURNS))
    (root / "dialogue-activity.json").write_text(json.dumps(DIALOGUE_ACTIVITY))
    (root / "dialogue-emissions.json").write_text(json.dumps(DIALOGUE_EMISSIONS))
    (root / "emit-metadata.json").write_text(json.dumps(emit_metadata))
    (root / "review.py").write_text(r'''import json,pathlib,sys
root=pathlib.Path(__file__).parent;p=json.load(sys.stdin)
with (root/'review-prompts.jsonl').open('a') as f:f.write(json.dumps(p)+'\n')
if 'intervals' in p:
    response={'segments':[{'index':s['index'],'text':'Bezahlte alte Antwort: '+(root/'dialogue-source.txt').read_text(),
                         'language':'de','gap':False} for s in p['intervals']]}
else:
    ids=[s['id'] for s in p['sources']]
    response={'schema_version':2,'turns':[{'source_ids':ids,'speakers':[speaker],'text':text,
        'language':'de','issues':[],'speaker_basis':'Semantic dialogue hypothesis, not certified voice identity.'}
        for speaker,text in json.loads((root/'dialogue-turns.json').read_text())]}
pathlib.Path(sys.argv[1]).write_text(json.dumps(response,ensure_ascii=False))
with (root/'review-raw.jsonl').open('a') as f:f.write(json.dumps(response,ensure_ascii=False)+'\n')
''')
    config.write_text(config.read_text().replace(str(root / "asr.py"), str(worker)).replace(
        "[asr.primeline]\n", "[asr.primeline]\nargs=" + json.dumps([
            "--require-local-attention", "--onnx-model", str(artifact)]) + "\n") +
        '\n[processing]\nmodel="primeline"\n[processing.processing]\nmode="whole_file"' +
        '\nmax_seconds=60.0\nmin_available_mib=1\n[processing.processing.alignment]\nblock_seconds=28.0\noverlap_seconds=0.0\n')
    pcm = root / "constructed-dialogue.wav"
    with wave.open(str(pcm), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\0\0" * 160000)
    source = root / "Синтетический диалог.v2.mp3"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(pcm),
                    "-y", str(source)], check=True, timeout=10)
    return config, source


def assert_whole_file_graph(env, config, project_name, project, *, fresh=True):
    response, code = request(env, "project.plan", {"project": project_name}, config)
    assert code == 0, response
    plan = response["result"]["plan"]
    assert "chunks" not in plan["stages"]
    selected = plan["stages"]["asr:primeline"]["selected_attempt"]
    dependencies = plan["attempts"][selected]["dependencies"]
    assert {plan["attempts"][dependency]["step"] for dependency in dependencies} == {"audio"}
    if fresh:
        assert not (project / "clips").exists()
        assert not (project / "chunks.json").exists()
        assert not (project / "processing-layout.json").exists()



def legacy_whole_file_checkpoint(project, *, artifacts=True):
    """Recreate schema-two whole-file graph identities, not fake cached hashes."""
    manifest = json.loads((project / "manifest.json").read_text())
    state_path = project / "workflow.json"
    state = json.loads(state_path.read_text())
    models = {model["role"]: [model["repo"], model["revision"]] for model in manifest["models"]}

    def fingerprint(step, parameters, dependencies):
        encoded = json.dumps([step, parameters, dependencies], sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    def adapter_parameters(role):
        adapter = manifest["diarization"] if role == "diarization" else manifest["asr"][role]
        script_hash = (manifest["diarization_script_sha256"] if role == "diarization"
                       else manifest["asr_script_sha256"][role])
        parameters = [adapter["program"], adapter["args"], adapter["threads"],
                      adapter["max_in_flight"], script_hash, models[role]]
        default_engine = "pyannote" if role == "diarization" else "nemo"
        if adapter.get("engine") not in (None, default_engine):
            parameters.append(adapter["engine"])
        return parameters

    old = {}
    old["audio"] = fingerprint("audio", ["audio-v1", manifest["input_sha256"]], [])
    old["chunks"] = fingerprint("chunks", ["processing-layout-v1", manifest["processing"]], [old["audio"]])
    old["asr:primeline"] = fingerprint("asr:primeline", adapter_parameters("primeline"), [old["chunks"]])
    old["diarization"] = fingerprint("diarization", adapter_parameters("diarization"), [old["audio"]])
    old["review-flags"] = fingerprint("review-flags", "review-flags-v1", [old["asr:primeline"], old["diarization"]])
    old["review"] = fingerprint("review", [manifest["llm"], manifest.get("review_rules_sha256"), "review-v1"],
                                [old["asr:primeline"]])
    # Graph migration does not change export inputs, including decoder evidence.
    old["export"] = state["stages"]["export"]["fingerprint"]
    state["stages"]["chunks"] = {
        "status": "ready", "attempts": 1, "fingerprint": old["chunks"],
        "output_sha256": None, "warning": None,
    }
    for step, value in old.items():
        state["stages"][step]["fingerprint"] = value
    state_path.write_text(json.dumps(state, ensure_ascii=False))
    execution_path = project / ".execution/state.json"
    store = json.loads(execution_path.read_text())
    audio_id = store["snapshot"]["stages"]["audio"]["selected_attempt"]
    insert_number = int(audio_id[1:]) + 1
    renamed = {attempt_id: f"a{int(attempt_id[1:]) + 1}"
               for attempt_id in store["snapshot"]["attempts"]
               if int(attempt_id[1:]) >= insert_number}

    def move_references(value):
        if isinstance(value, str):
            return renamed.get(value, value)
        if isinstance(value, list):
            return [move_references(item) for item in value]
        if isinstance(value, dict):
            return {renamed.get(key, key): move_references(item) for key, item in value.items()}
        return value

    store = move_references(store)
    store["next_attempt"] += 1
    snapshot = store["snapshot"]
    chunk_id = f"a{insert_number}"
    chunks_attempt = json.loads(json.dumps(snapshot["attempts"][audio_id]))
    chunks_attempt.update(id=chunk_id, step="chunks", dependencies=[audio_id], artifact=None,
                          fragments=[0], done=[0])
    snapshot["attempts"][chunk_id] = chunks_attempt
    chunks_stage = json.loads(json.dumps(snapshot["stages"]["audio"]))
    chunks_stage.update(selected_attempt=chunk_id, active_attempt=None, units=[0], done=[0],
                        unit="fragments", numeric_done=1, numeric_total=1)
    snapshot["stages"]["chunks"] = chunks_stage
    snapshot["mode_steps"].append("chunks")
    for attempt in snapshot["attempts"].values():
        if attempt["step"] == "asr:primeline":
            attempt["dependencies"] = [chunk_id]
        artifact = attempt.get("artifact")
        if artifact and attempt["step"] in old:
            artifact["fingerprint"] = old[attempt["step"]]
            version_path = Path(artifact["path"]) / ".asr-version.json"
            if version_path.is_file():
                version = json.loads(version_path.read_text())
                version["attempt_id"] = attempt["id"]
                version["fingerprint"] = artifact["fingerprint"]
                version_bytes = json.dumps(version, separators=(",", ":"), ensure_ascii=False).encode()
                version_path.write_bytes(version_bytes)
                artifact["sha256"] = hashlib.sha256(version_bytes).hexdigest()
    execution_path.write_text(json.dumps(store, ensure_ascii=False))
    if artifacts:
        with wave.open(str(project / "audio.wav")) as wav:
            duration = wav.getnframes() / wav.getframerate()
        interval = {"start": 0.0, "end": duration}
        (project / "chunks.json").write_text(json.dumps([interval]))
        (project / "processing-layout.json").write_text(json.dumps({
            "schema_version": 1, "coordinate_origin": "normalized_audio_seconds",
            "input_sha256": manifest["input_sha256"], "plan": manifest["processing"],
            "layout": {"asr": [{"context": interval, "core": interval}],
                       "alignment": [{"context": interval, "core": interval}]},
        }))
        (project / "clips").mkdir()
    return chunk_id, snapshot


def assert_dialogue_export(response, *, timed=False):
    export, txt = read_export(response)
    assert export["review_contract"] == "conversation-v2"
    expected_texts = [text for _, text in DIALOGUE_TURNS]
    assert export["alignment_sha256"] is None and export["utterances_sha256"] is None
    expected_speakers = [[speaker] for speaker, _ in DIALOGUE_TURNS]
    assert [turn["text"] for turn in export["reviewed"]["turns"]] == expected_texts
    assert [turn["text"] for turn in export["turns"]] == expected_texts
    assert [turn["speakers"] for turn in export["reviewed"]["turns"]] == expected_speakers
    assert [turn["speakers"] for turn in export["turns"]] == expected_speakers
    lines = txt.splitlines()
    assert len(lines) == len(DIALOGUE_TURNS)
    for index, (line, (speaker, text)) in enumerate(zip(lines, DIALOGUE_TURNS)):
        turn = export["turns"][index]
        if timed:
            start, end, _ = DIALOGUE_ACTIVITY[index]
            timing = turn["timing"]
            assert timing["start"] == pytest.approx(start)
            assert timing["end"] == pytest.approx(end)
            assert timing["provenance"] == "decoder_emission_native_speech_envelope"
            assert timing["start_is_scope_boundary"] is False
            assert timing["end_is_scope_boundary"] is False
            assert turn["start_hint"]["seconds"] == pytest.approx(start)
            prefix = f"[~00:{int(start):02d}–00:{int(end):02d}] "
        else:
            assert turn["timing"] is None and turn["start_hint"] is None
            prefix = "[Unknown time] "
        assert line == prefix + speaker + ": " + text
    assert "[Gap]" not in txt and "[неразборчиво]" not in txt


@pytest.mark.parametrize("asr_edits", [False, True], ids=["exact-text", "corrected-asr-text"])
def test_no_alignment_decoder_evidence_restores_native_speech_envelopes(installation, asr_edits):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout, asr_edits=asr_edits)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response, timed=True)
    project = Path(layout["projects"]) / "conversation"
    export, _ = read_export(response)
    accepted = checkpoint(project)["accepted"]
    assert export["reviewed"]["turns"] == accepted["turns"]
    assert len({tuple(turn["source_ids"]) for turn in accepted["turns"]}) == 1
    assert accepted["turns"][0]["source_ids"]
    # Silence is not collapsed; the interruption overlaps the unfinished turn.
    timings = [turn["timing"] for turn in export["turns"]]
    assert timings[0]["start"] == pytest.approx(0.4)
    assert timings[0]["end"] < timings[1]["start"]
    assert timings[3]["start"] < timings[2]["end"]
    assert timings[4]["start"] > timings[3]["end"]
    assert Path(response["result"]["exports"]["txt"]).name == source.stem + ".txt"
    assert export["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    stages = response["result"]["status"]["stages"]
    assert "alignment" not in stages and "utterances" not in stages
    assert "chunks" not in stages
    assert_whole_file_graph(env, config, "conversation", project)
    assert not (project / "alignment.json").exists()
    assert not (project / "utterances.json").exists()
    original_path = project / "primeline/00000.json"
    original_bytes = original_path.read_bytes()
    original = json.loads(original_bytes)["text"]
    assert original == (root / "dialogue-source.txt").read_text()
    if asr_edits:
        assert "Dann könne wir—" in original and "ich mach das." in original
        assert "Dann können wir—" in export["turns"][2]["text"]
        assert "ich mache das." in export["turns"][-1]["text"]
    sidecar = json.loads((project / "primeline/00000.json.alignment.json").read_text())
    source_bytes = original.encode()
    assert sidecar["source_text_sha256"] == hashlib.sha256(source_bytes).hexdigest()
    assert sidecar["audio"]["sha256"] == hashlib.sha256((project / "audio.wav").read_bytes()).hexdigest()
    assert sidecar["model"]["repo"] == "primeline" and sidecar["model"]["revision"] == "test"
    assert sidecar["model"]["artifact_manifest_sha256"] == hashlib.sha256(
        (root / "synthetic-onnx-artifact/.shum-primeline-onnx.json").read_bytes()).hexdigest()
    assert any(len(token["token"].encode()) != len(token["token"]) for token in sidecar["tokens"])
    for token in sidecar["tokens"]:
        start_byte, end_byte = token["text_byte_range"]
        assert source_bytes[start_byte:end_byte].decode() == token["token"]
    asr = invocations(root, "asr-invocations.jsonl")
    dia = invocations(root, "dia-invocations.jsonl")
    prompts = invocations(root, "review-prompts.jsonl")
    paid = raw_replies(project)
    assert len(asr) == len(dia) == len(prompts) == 1
    assert Path(asr[0]["input"]) == project / "audio.wav"
    assert Path(dia[0]["input"]) == project / "audio.wav"
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response, timed=True)
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert invocations(root, "dia-invocations.jsonl") == dia
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert raw_replies(project) == paid
    assert checkpoint(project)["accepted"] == accepted
    assert original_path.read_bytes() == original_bytes
    assert_whole_file_graph(env, config, "conversation", project)


@pytest.mark.parametrize("case", ["missing-native-boundary", "overlapping-native-voices"])
def test_no_alignment_decoder_emissions_do_not_choose_voice_or_invent_word_endpoints(installation, case):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout)
    if case == "missing-native-boundary":
        # The answer still has a decoder anchor, but no observed speech end.
        activity = [row for index, row in enumerate(DIALOGUE_ACTIVITY) if index != 1]
        (root / "dialogue-activity.json").write_text(json.dumps(activity))
    else:
        emissions = list(DIALOGUE_EMISSIONS)
        emissions[2] = 4.5
        (root / "dialogue-emissions.json").write_text(json.dumps(emissions))
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    export, txt = read_export(response)
    assert [turn["text"] for turn in export["turns"]] == [text for _, text in DIALOGUE_TURNS]
    assert [turn["speakers"] for turn in export["turns"]] == [[speaker] for speaker, _ in DIALOGUE_TURNS]
    assert len(txt.splitlines()) == len(DIALOGUE_TURNS)
    if case == "missing-native-boundary":
        turn = export["turns"][1]
        assert turn["timing"] is None
        assert turn["start_hint"]["seconds"] == pytest.approx(2.6)
        assert turn["start_hint"]["provenance"] == "observed_tdt_emission_anchor_not_word_onset"
        assert txt.splitlines()[1] == "[~00:02] speaker_2: Ja."
    else:
        # An emission inside both voices supports their union, not selection of
        # the semantic actor's label, a dominant voice, or a midpoint speaker.
        turn = export["turns"][2]
        assert turn["timing"]["start"] == pytest.approx(3.4)
        assert turn["timing"]["end"] == pytest.approx(5.4)
        assert turn["timing"]["provenance"] == "decoder_emission_native_speech_envelope"
        assert turn["timing"]["start_is_scope_boundary"] is False
        assert turn["timing"]["end_is_scope_boundary"] is False
        assert txt.splitlines()[2] == "[~00:03–00:05] speaker_1: Dann können wir—"
    project = Path(layout["projects"]) / "conversation"
    assert export["reviewed"]["turns"] == checkpoint(project)["accepted"]["turns"]
    assert len(invocations(root, "asr-invocations.jsonl")) == 1
    assert len(invocations(root, "review-prompts.jsonl")) == 1


def test_no_alignment_sidecar_changes_only_rebuild_export_without_paid_or_asr_replay(installation):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response, timed=True)
    project = Path(layout["projects"]) / "conversation"
    sidecar_path = project / "primeline/00000.json.alignment.json"
    sidecar_bytes = sidecar_path.read_bytes()
    accepted = checkpoint(project)["accepted"]
    paid = raw_replies(project)
    asr = invocations(root, "asr-invocations.jsonl")
    dia = invocations(root, "dia-invocations.jsonl")
    prompts = invocations(root, "review-prompts.jsonl")
    original_path = project / "primeline/00000.json"
    original_bytes = original_path.read_bytes()
    # Existing timed exports must not remain cached after the evidence vanishes.
    sidecar_path.unlink()
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response)
    assert not sidecar_path.exists()
    sidecar_path.write_bytes(sidecar_bytes)
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response, timed=True)
    # Move just the answer's free decoder evidence into another native interval.
    # Its semantic actor must not dictate an acoustic label mapping or duration.
    changed = json.loads(sidecar_bytes)
    answer = next(token for token in changed["tokens"] if token["token"].strip() == "Ja.")
    answer["emission_seconds"] = 3.5
    sidecar_path.write_text(json.dumps(changed, ensure_ascii=False))
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    export, txt = read_export(response)
    assert export["turns"][1]["timing"]["start"] == pytest.approx(3.4)
    assert export["turns"][1]["timing"]["end"] == pytest.approx(4.8)
    assert txt.splitlines()[1] == "[~00:03–00:04] speaker_2: Ja."
    assert export["reviewed"]["turns"] == accepted["turns"]
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert invocations(root, "dia-invocations.jsonl") == dia
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert raw_replies(project) == paid
    assert checkpoint(project)["accepted"] == accepted
    assert original_path.read_bytes() == original_bytes


@pytest.mark.parametrize("damage", [
    "malformed_json", "audio_hash", "source_hash", "model_repo", "model_revision",
    "artifact_manifest_hash", "unicode_byte_range", "nonmonotonic_emissions", "audio_origin",
])
def test_no_alignment_invalid_decoder_sidecar_rejects_stale_export_without_replay(installation, damage):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response, timed=True)
    project = Path(layout["projects"]) / "conversation"
    sidecar_path = project / "primeline/00000.json.alignment.json"
    sidecar_bytes = sidecar_path.read_bytes()
    accepted = checkpoint(project)["accepted"]
    paid = raw_replies(project)
    asr = invocations(root, "asr-invocations.jsonl")
    dia = invocations(root, "dia-invocations.jsonl")
    prompts = invocations(root, "review-prompts.jsonl")
    original_path = project / "primeline/00000.json"
    original_bytes = original_path.read_bytes()
    changed = json.loads(sidecar_bytes)
    if damage == "malformed_json":
        sidecar_path.write_text("{")
    else:
        if damage == "audio_hash":
            changed["audio"]["sha256"] = "0" * 64
        elif damage == "source_hash":
            changed["source_text_sha256"] = "0" * 64
        elif damage == "model_repo":
            changed["model"]["repo"] = "another-model"
        elif damage == "model_revision":
            changed["model"]["revision"] = "another-revision"
        elif damage == "artifact_manifest_hash":
            changed["model"]["artifact_manifest_sha256"] = "0" * 64
        elif damage == "unicode_byte_range":
            token = next(token for token in changed["tokens"] if "ü" in token["token"])
            token["text_byte_range"][1] = token["text_byte_range"][0] + len(token["token"])
        elif damage == "nonmonotonic_emissions":
            changed["tokens"][1]["emission_seconds"] = 0.1
        elif damage == "audio_origin":
            changed["coordinates"]["origin"] = "first_speech_start"
        sidecar_path.write_text(json.dumps(changed, ensure_ascii=False))
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 1 and response["error"]["code"] == "workflow_failed", response
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert invocations(root, "dia-invocations.jsonl") == dia
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert raw_replies(project) == paid
    assert checkpoint(project)["accepted"] == accepted
    assert original_path.read_bytes() == original_bytes
    # Repairing only the evidence resumes the same already-paid review.
    sidecar_path.write_bytes(sidecar_bytes)
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response, timed=True)
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert invocations(root, "dia-invocations.jsonl") == dia
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert raw_replies(project) == paid
    assert checkpoint(project)["accepted"] == accepted
    assert original_path.read_bytes() == original_bytes


@pytest.mark.parametrize("legacy_graph", [False, True], ids=["fresh-graph", "old-chunks-graph"])
def test_no_alignment_compaction_keeps_decoder_evidence_for_cached_timed_recovery(installation, legacy_graph):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    original_export, original_txt = read_export(response)
    assert_dialogue_export(response, timed=True)
    project = Path(layout["projects"]) / "conversation"
    if legacy_graph:
        legacy_whole_file_checkpoint(project)
    original_paid = raw_replies(project)
    original_asr = (project / "primeline/00000.json").read_bytes()
    normalized_audio = (project / "audio.wav").read_bytes()
    original_accepted = checkpoint(project)["accepted"]
    original_calls = {name: invocations(root, name) for name in (
        "asr-invocations.jsonl", "dia-invocations.jsonl", "review-prompts.jsonl",
    )}
    response, code = request(env, "project.compact", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["storage"]["already_compacted"] is False, response
    response, code = request(env, "workflow.resume", {"project": "conversation", "no_quality": True}, config)
    assert code == 0 and response["result"]["storage"]["compacted"] is True, response
    assert read_export(response) == (original_export, original_txt)
    assert {name: invocations(root, name) for name in original_calls} == original_calls
    restored = Path(layout["projects"]) / "recovered"
    restored.mkdir()
    with tarfile.open(project / "diagnostics.tar.gz") as archive:
        archive.extractall(restored, filter="data")
    (restored / "audio.wav").write_bytes(normalized_audio)
    response, code = request(env, "workflow.resume", {"project": "recovered"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    recovered_export, recovered_txt = read_export(response)
    assert recovered_txt == original_txt
    assert [turn["timing"] for turn in recovered_export["turns"]] == [
        turn["timing"] for turn in original_export["turns"]
    ]
    assert checkpoint(restored)["accepted"] == original_accepted
    assert raw_replies(restored) == original_paid
    assert (restored / "primeline/00000.json").read_bytes() == original_asr
    assert {name: invocations(root, name) for name in original_calls} == original_calls
    assert_whole_file_graph(env, config, "recovered", restored, fresh=not legacy_graph)


def test_no_alignment_whole_file_preserves_questions_short_replies_and_interruptions(installation):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout, emit_metadata=False)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response)
    project = Path(layout["projects"]) / "conversation"
    assert len(invocations(root, "asr-invocations.jsonl")) == 1
    assert len(invocations(root, "dia-invocations.jsonl")) == 1
    assert len(invocations(root, "review-prompts.jsonl")) == 1
    stages = response["result"]["status"]["stages"]
    assert "alignment" not in stages and "utterances" not in stages
    original = json.loads((project / "primeline/00000.json").read_text())
    assert original["text"] == " ".join(text for _, text in DIALOGUE_TURNS)
    assert not list(project.rglob("*alignment*"))
    assert not (project / "utterances.json").exists()
    accepted = checkpoint(project)["accepted"]["turns"]
    assert len(accepted) == len(DIALOGUE_TURNS)
    assert [turn["text"] for turn in accepted] == [text for _, text in DIALOGUE_TURNS]
    # Simulate an old cached ASR result even after decoder capture becomes
    # available: resume must not fill absent evidence by rerunning paid work.
    (root / "emit-metadata.json").write_text("true")
    asr = invocations(root, "asr-invocations.jsonl")
    dia = invocations(root, "dia-invocations.jsonl")
    prompts = invocations(root, "review-prompts.jsonl")
    paid = raw_replies(project)
    response, code = request(env, "workflow.resume", {"project": "conversation"}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert_dialogue_export(response)
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert invocations(root, "dia-invocations.jsonl") == dia
    assert invocations(root, "review-prompts.jsonl") == prompts
    assert raw_replies(project) == paid
    assert not (project / "primeline/00000.json.alignment.json").exists()



def test_no_alignment_legacy_paid_checkpoint_resumes_then_explicit_review_rerun_restores_dialogue(installation):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout, emit_metadata=False)
    project_name = "whole-file-paid-legacy"
    response, code = request(env, "workflow.step", {
        "project": project_name, "input": str(source), "step": "review-flags", "no_quality": True,
    }, config)
    assert code == 0 and response["result"]["outcome"] == "stage_complete", response
    project = Path(layout["projects"]) / project_name
    # A real legacy Decisions artifact represents an already-paid reply from
    # the previous whole-file interval workflow; importing it must not call LLM.
    paid_text = "Bezahlte alte Antwort: " + " ".join(text for _, text in DIALOGUE_TURNS)
    reviews = project / "reviews"
    reviews.mkdir(exist_ok=True)
    paid = reviews / "00000.json"
    paid.write_text(json.dumps({"segments": [{
        "index": 0, "text": paid_text, "language": "de", "gap": False,
    }]}, ensure_ascii=False))
    saved_paid = paid.read_bytes()
    asr = invocations(root, "asr-invocations.jsonl")
    dia = invocations(root, "dia-invocations.jsonl")
    assert len(asr) == 1 and len(dia) == 1
    response, code = request(env, "workflow.resume", {"project": project_name}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    _, txt = read_export(response)
    assert paid_text in txt
    assert paid.read_bytes() == saved_paid
    assert invocations(root, "review-prompts.jsonl") == []
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert invocations(root, "dia-invocations.jsonl") == dia
    assert not (reviews / "conversation-transport.json").exists()
    response, code = request(env, "workflow.resume", {"project": project_name}, config)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    assert invocations(root, "review-prompts.jsonl") == []
    response, code = request(env, "workflow.rerun", {
        "project": project_name, "step": "review",
    }, config)
    assert code == 0 and response["result"]["status"]["stages"]["export"]["status"] == "ready", response
    assert_dialogue_export(response)
    assert len(invocations(root, "review-prompts.jsonl")) == 1
    assert invocations(root, "asr-invocations.jsonl") == asr
    assert invocations(root, "dia-invocations.jsonl") == dia
    archived = list((project / "attempts/review").rglob("00000.json"))
    assert any(path.read_bytes() == saved_paid for path in archived)
    assert not list(project.rglob("*alignment*"))
    assert not (project / "utterances.json").exists()
    assert len(checkpoint(project)["accepted"]["turns"]) == len(DIALOGUE_TURNS)



@pytest.mark.parametrize("artifacts", [True, False], ids=["saved-layout", "missing-incidental-files"])
def test_old_whole_file_graph_migrates_without_replaying_asr_or_paid_review(installation, artifacts):
    root, env, layout = installation
    config, source = whole_file_dialogue_config(root, layout)
    response, code = start(env, config, source)
    assert code == 0 and response["result"]["outcome"] == "complete", response
    project = Path(layout["projects"]) / "conversation"
    exports = {key: Path(path).read_bytes() for key, path in response["result"]["exports"].items()}
    chunk_id, old_plan = legacy_whole_file_checkpoint(project, artifacts=artifacts)
    manifest_bytes = (project / "manifest.json").read_bytes()
    state = json.loads((project / "workflow.json").read_text())
    old_fingerprints = {step: stage["fingerprint"] for step, stage in state["stages"].items()}
    asr_bytes = (project / "primeline/00000.json").read_bytes()
    audio_bytes = (project / "audio.wav").read_bytes()
    audio_mtime = (project / "audio.wav").stat().st_mtime_ns
    asr_id = old_plan["stages"]["asr:primeline"]["selected_attempt"]
    asr_artifact = old_plan["attempts"][asr_id]["artifact"]
    frozen_version = Path(asr_artifact["path"]) / ".asr-version.json"
    frozen_version_bytes = frozen_version.read_bytes()
    accepted = checkpoint(project)["accepted"]
    paid = raw_replies(project)
    assert paid
    historical = {name: (project / name).read_bytes() for name in (
        "chunks.json", "processing-layout.json",
    ) if (project / name).exists()}
    calls = {name: invocations(root, name) for name in (
        "asr-invocations.jsonl", "dia-invocations.jsonl", "review-prompts.jsonl",
    )}
    for _ in range(2):
        response, code = request(env, "workflow.resume", {"project": "conversation", "no_quality": True}, config)
        assert code == 0 and response["result"]["outcome"] == "complete", response
        assert_dialogue_export(response, timed=True)
        assert_whole_file_graph(env, config, "conversation", project, fresh=not artifacts)
        assert {key: Path(path).read_bytes() for key, path in response["result"]["exports"].items()} == exports
        assert (project / "manifest.json").read_bytes() == manifest_bytes
        assert (project / "primeline/00000.json").read_bytes() == asr_bytes
        assert (project / "audio.wav").read_bytes() == audio_bytes
        assert (project / "audio.wav").stat().st_mtime_ns == audio_mtime
        assert frozen_version.read_bytes() == frozen_version_bytes
        assert checkpoint(project)["accepted"] == accepted
        assert raw_replies(project) == paid
        assert {name: invocations(root, name) for name in calls} == calls
        assert {name: (project / name).read_bytes() for name in historical} == historical
        migrated = json.loads((project / "workflow.json").read_text())
        assert "chunks" not in migrated["stages"]
        for step in migrated["stages"]:
            if step != "audio":
                assert migrated["stages"][step]["fingerprint"] == old_fingerprints[step]
        plan_response, plan_code = request(env, "project.plan", {"project": "conversation"}, config)
        assert plan_code == 0, plan_response
        plan = plan_response["result"]["plan"]
        assert "chunks" not in plan["mode_steps"] and "chunks" not in plan["skipped"]
        assert plan["attempts"][chunk_id] == old_plan["attempts"][chunk_id]
        assert plan["attempts"][asr_id]["artifact"] == asr_artifact
        for step, stage in old_plan["stages"].items():
            if step != "chunks":
                assert plan["stages"][step]["selected_attempt"] == stage["selected_attempt"]
