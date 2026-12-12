import itertools
import json
from pathlib import Path
import wave

import pytest

from alignment.core import AlignmentError, forced_lcs, gate, lexical, references, tdt_words, text_hash, xlsr_gate
from alignment.backends import LocalBackend, artifact, digest
from alignment.worker import atomic_write, process_batch, run


def row(spelling, first=10):
    frames = [[i, i+1] for i in range(first, first+len(spelling))]
    return {"romanized": spelling, "frames": frames, "scores": [0.9]*len(spelling),
            "support": [first*0.02, (first+len(spelling)-1)*0.02+0.025]}


class Fake:
    encodes = 0
    def __init__(self, resources, limits):
        self.metrics = {"mms_encoder_calls": 0, "recognition_calls": 0}
    def encode(self, audio, sha, window, range_identity=None):
        Fake.encodes += 1
        self.metrics["mms_encoder_calls"] += 1
        return [{"character": c, "frames": [10+i, 11+i]} for i, c in enumerate("ein")], [{"start": 0, "end": 2}]
    def align(self, units, language):
        if len(units) > 1:
            return [{"romanized": "", "frames": [], "scores": [], "reason": "unsupported",
                     "unit_byte_range": u["byte_range"], "source_unit_text": u["text"]} for u in units]
        data = [row("ein") if u["text"] == "ein" else {
            "romanized": "", "frames": [], "scores": [], "reason": "unsupported"}
                for u in units]
        for u, entry in zip(units, data):
            entry.update(unit_byte_range=u["byte_range"], source_unit_text=u["text"])
        return data


@pytest.fixture
def audio_request(tmp_path):
    path = tmp_path/"clip.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(b"\0\0"*32000)
    return {"schema_version": 1, "audio": {"path": str(path), "sha256": digest(path),
            "local_window": [0, 2], "global_window": [7, 9], "global_offset": 7},
            "sources": [{"source_id": "arbitrary", "source_text_sha256": text_hash("ein"),
                         "text": "ein", "language": "de"}]}


RESOURCES = {"schema_version": 1, "score_boundary": -4.684376684060628}


@pytest.mark.parametrize("threads", [1, 3, 6])
def test_caller_thread_limit_reaches_backend_unchanged(audio_request, threads):
    seen = []
    def factory(resources, limits):
        seen.append(limits["threads"])
        return Fake(resources, limits)
    run(audio_request, {**RESOURCES, "limits": {"threads": threads}}, factory)
    assert seen == [threads]


@pytest.mark.parametrize("threads", [0, 7, True, 3.0])
def test_invalid_threads_fail_before_backend_loading(audio_request, threads):
    def factory(resources, limits):
        pytest.fail("invalid limits must fail before model loading")
    with pytest.raises(AlignmentError, match="invalid CPU"):
        run(audio_request, {**RESOURCES, "limits": {"threads": threads}}, factory)


def xlsr_word(text):
    characters = [LocalBackend._xlsr_character(c, 20+2*i, 21+2*i)
                  for i, c in enumerate(text)]
    return {"text": text, "characters": characters,
            "left_delimiter": [0.2, 0.225], "right_delimiter": [1.6, 1.625]}


def xlsr_rows(units):
    return [{"unit_byte_range": u["byte_range"], "source_unit_text": u["text"],
             "characters": xlsr_word(u["text"].casefold())["characters"], "score": -0.01}
            for u in units]


class XlsrFake(Fake):
    def __init__(self, resources, limits):
        super().__init__(resources, limits)
        self.metrics["xlsr_encoder_calls"] = 0

    def xlsr_align(self, units):
        self.metrics["xlsr_encoder_calls"] = 1
        return xlsr_rows(units), [xlsr_word("dialogs")]


@pytest.mark.parametrize("count", [1, 2, 5])
def test_xlsr_optional_shared_encoder_preserves_sources(audio_request, count):
    text = "Dialogs!"
    audio_request["sources"] = [
        {"source_id": f"opaque-{i}", "text": text, "source_text_sha256": text_hash(text), "language": "de"}
        for i in range(count)]
    result = run(audio_request, {**RESOURCES, "xlsr": {"languages": ["de"]}}, XlsrFake)
    assert result["metrics"]["xlsr_encoder_calls"] == 1
    for source in result["sources"]:
        unit = source["units"][0]
        assert source["text"] == text
        assert unit["candidate_proposals"][0]["algorithm"] == "xlsr_delimited_greedy_ctc_vad"
        assert unit["uncertainty_envelope"] == [0.2, 1.625]
        assert unit["word_start"] is unit["word_end"] is None


@pytest.mark.parametrize("language,text", [("de", "ein"), ("ru", "Dialogs"), ("de", "")])
def test_xlsr_not_called_when_resolved_empty_or_language_ineligible(audio_request, language, text):
    source = audio_request["sources"][0]
    source.update(text=text, source_text_sha256=text_hash(text), language=language)
    result = run(audio_request, {**RESOURCES, "xlsr": {"languages": ["de"]}}, XlsrFake)
    assert result["metrics"]["xlsr_encoder_calls"] == 0


@pytest.mark.parametrize("canonical,observed", [
    ("kein", "ein"), ("abhängige", "unabhängige"), ("nicht", "ein"),
    ("Dialoges", "dialogs"), ("не", "нет"), ("Dialogs Dialogs", "dialogs"),
])
def test_xlsr_whole_word_identity_controls(canonical, observed):
    units = lexical(canonical)
    proposals, reasons = xlsr_gate(units, xlsr_rows(units), [xlsr_word(observed)],
                                   [{"start": 0, "end": 2}], 2, 10000)
    assert not any(proposals)
    assert all("no_all_optimal_whole_greedy_word_identity" in r for r in reasons)


@pytest.mark.parametrize("failure", ["left", "right", "score", "frames", "speech"])
def test_xlsr_all_prerequisites(failure):
    units = lexical("Dialogs")
    evidence, greedy = xlsr_rows(units), [xlsr_word("dialogs")]
    speech = [{"start": 0, "end": 2}]
    if failure in ("left", "right"):
        greedy[0][failure+"_delimiter"] = None
    elif failure == "score":
        evidence[0]["score"] = -9
    elif failure == "frames":
        c = evidence[0]["characters"][0]
        c["frames"] = [18, 19]
        c["support"] = LocalBackend._xlsr_support(18, 19)
    else:
        speech = []
    proposals, reasons = xlsr_gate(units, evidence, greedy, speech, 2, 10000)
    assert proposals == [None]
    assert reasons[0]


@pytest.mark.parametrize("kind", ["forced", "greedy"])
@pytest.mark.parametrize("last,accepted", [(80, True), (81, False)])
def test_xlsr_delimiter_frame_containment(kind, last, accepted):
    units = lexical("a")
    evidence, greedy = xlsr_rows(units), [xlsr_word("a")]
    evidence[0]["characters"] = [LocalBackend._xlsr_character("a", 79, 80)]
    greedy[0]["characters"] = [LocalBackend._xlsr_character("a", 79, 80)]
    characters = evidence[0]["characters"] if kind == "forced" else greedy[0]["characters"]
    characters[0] = LocalBackend._xlsr_character("a", 79, last)
    proposals, reasons = xlsr_gate(units, evidence, greedy, [{"start": 0, "end": 2}], 2, 10000)
    assert (proposals[0] is not None) == accepted
    assert reasons[0] == ([] if accepted else ["xlsr_character_overlaps_delimiter_frame"])


@pytest.mark.parametrize("conflict,accepted", [
    ([0.38, 0.865], False), ([0.58, 0.765], False), ([0.38, 0.765], False),
    ([0.58, 0.865], True), ([0.59, 0.88], True),
])
def test_composed_envelopes_reject_regression_without_resetting_baseline(
        audio_request, monkeypatch, conflict, accepted):
    def candidate(bounds):
        return {"algorithm": "synthetic", "uncertainty_envelope": bounds,
                "speech_support_regions": [{"start": bounds[0], "end": bounds[1]}],
                "quality": {"presenceUnverified": True, "fullWordPresence": False}}

    monkeypatch.setattr("alignment.worker.gate", lambda *args: (
        [candidate([0.58, 0.865]), None, candidate(conflict), candidate([0.6, 0.9])],
        [[], ["synthetic_unresolved"], [], []]))
    text = "a b c d"
    audio_request["sources"] = [
        {"source_id": str(i), "text": text, "source_text_sha256": text_hash(text), "language": "de"}
        for i in range(2)]
    result = run(audio_request, RESOURCES, Fake)
    for source in result["sources"]:
        units = source["units"]
        assert [u["text"] for u in units] == ["a", "b", "c", "d"]
        rejected = units[2]
        if accepted:
            assert rejected["candidate_proposals"]
            assert rejected["quality_rejections"] == []
            assert rejected["uncertainty_envelope"] == conflict
        else:
            assert rejected["quality_rejections"] == ["cross_unit_uncertainty_envelope_regression"]
            assert rejected["timestamp_precision"] == "unresolved"
            assert rejected["candidate_proposals"] == []
            assert rejected["speech_support_regions"] == rejected["global_speech_support_regions"] == []
            assert rejected["uncertainty_envelope"] is rejected["global_uncertainty_envelope"] is None
        assert units[1]["quality_rejections"] == ["synthetic_unresolved"]
        assert bool(units[0]["candidate_proposals"]) == accepted
        if not accepted:
            assert units[0]["quality_rejections"] == ["cross_unit_uncertainty_envelope_regression"]
        assert units[3]["global_uncertainty_envelope"] == [7.6, 7.9]


@pytest.mark.parametrize("bounds,retained", [
    ([[0.4, 0.6], [0.2, 0.8], [0.3, 1.0]], []),
    ([[0.4, 0.6], [0.5, 0.8], [0.2, 0.9], [0.3, 1.0]], []),
    ([[0.2, 0.6], [0.3, 0.8], [0.3, 0.8]], [0, 1, 2]),
])
def test_snapshot_gate_rejects_both_endpoints_and_preserves_forward_overlap(
        audio_request, monkeypatch, bounds, retained):
    proposals = [
        {"algorithm": "synthetic", "uncertainty_envelope": b,
         "speech_support_regions": [{"start": b[0], "end": b[1]}],
         "quality": {"presenceUnverified": True, "fullWordPresence": False}}
        for b in bounds]
    monkeypatch.setattr("alignment.worker.gate", lambda *args: (proposals, [[] for _ in bounds]))
    text = " ".join("abcd"[:len(bounds)])
    audio_request["sources"][0].update(text=text, source_text_sha256=text_hash(text))
    units = run(audio_request, RESOURCES, Fake)["sources"][0]["units"]
    assert len(units) == len(bounds)
    assert [i for i, u in enumerate(units) if u["candidate_proposals"]] == retained
    surviving = [u["uncertainty_envelope"] for u in units if u["candidate_proposals"]]
    assert all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(surviving, surviving[1:]))
    for i, unit in enumerate(units):
        if i not in retained:
            assert unit["quality_rejections"] == ["cross_unit_uncertainty_envelope_regression"]
            assert unit["uncertainty_envelope"] is None
            assert unit["speech_support_regions"] == []


@pytest.mark.parametrize("failure", ["nan", "bounds", "refs", "omitted", "delimiter_order"])
def test_xlsr_corrupt_evidence_explicit_failure(failure):
    units = lexical("Dialogs")
    evidence = xlsr_rows(units)
    greedy = [xlsr_word("dialogs")]
    if failure == "nan":
        evidence[0]["score"] = float("nan")
    elif failure == "bounds":
        evidence[0]["characters"][0]["support"] = [0, 3]
    elif failure == "refs":
        evidence[0]["unit_byte_range"] = [0, 1]
    elif failure == "omitted":
        evidence = []
    else:
        greedy[0]["left_delimiter"] = [1.7, 1.8]
    with pytest.raises(AlignmentError):
        xlsr_gate(units, evidence, greedy, [{"start": 0, "end": 2}], 2, 10000)


@pytest.mark.parametrize("failure", [None, "revision", "language", "boundary", "license", "calibration"])
def test_xlsr_pinned_manifest_validation_without_model(tmp_path, monkeypatch, failure):
    from alignment.core import XLSR_SCORE_BOUNDARY
    files = {name: "0"*64 for name in ("pytorch_model.bin", "config.json", "vocab.json", "preprocessor_config.json")}
    files["pytorch_model.bin"] = "bff6d75ab89d8ca9cd103df9beb9c10f547501cf5a34aeabea1c8d736c1b81cb"
    manifest = tmp_path/"manifest.json"
    data = {"id": "jonatasgrosman/wav2vec2-large-xlsr-53-german",
            "revision": "4b8a02957378d0f2da2ef74091156b032c485a89", "license": "Apache-2.0",
            "downloaded_files": [{"name": name, "sha256": sha} for name, sha in files.items()]}
    manifest.write_text(json.dumps(data))
    backend = LocalBackend.__new__(LocalBackend)
    backend.xlsr_resource = {"directory": str(tmp_path), "model_id": data["id"],
        "revision": data["revision"], "license": data["license"], "files": files,
        "manifest": {"path": str(manifest), "sha256": digest(manifest)}, "languages": ["de"],
        "score_boundary": XLSR_SCORE_BOUNDARY, "calibration": {"provenance": "frozen prior controls"}}
    monkeypatch.setattr("alignment.backends.artifact", lambda spec: Path(spec["path"]))
    if failure == "revision":
        backend.xlsr_resource["revision"] = "wrong"
    elif failure == "language":
        backend.xlsr_resource["languages"] = ["ru"]
    elif failure == "boundary":
        backend.xlsr_resource["score_boundary"] = -1
    elif failure == "license":
        backend.xlsr_resource["license"] = "unknown"
    elif failure == "calibration":
        backend.xlsr_resource["calibration"] = {}
    if failure is None:
        backend._verify_xlsr()
    else:
        with pytest.raises(AlignmentError):
            backend._verify_xlsr()


def test_xlsr_memory_guard_precedes_extra_backend_loading(monkeypatch):
    backend = LocalBackend.__new__(LocalBackend)
    backend.limits = {"min_available_bytes": 6*1024**3}
    checked = []

    def insufficient(minimum):
        checked.append(minimum)
        raise AlignmentError("insufficient available memory for alignment")

    monkeypatch.setattr("alignment.backends.memory_guard", insufficient)
    with pytest.raises(AlignmentError, match="insufficient available memory"):
        backend.xlsr_align([])
    assert checked == [6*1024**3]


@pytest.mark.parametrize("count", [1, 2, 5])
def test_single_audio_pass_any_sources(audio_request, count):
    request = audio_request
    request["sources"] = [{**request["sources"][0], "source_id": f"source-{i}"} for i in range(count)]
    Fake.encodes = 0
    result = run(request, RESOURCES, Fake)
    assert Fake.encodes == 1
    assert len(result["sources"]) == count
    assert result["metrics"]["recognition_calls"] == 0
    for source in result["sources"]:
        u = source["units"][0]
        assert u["word_start"] is u["word_end"] is None
        assert u["candidate_proposals"][0]["quality"]["fullWordPresence"] is False
        assert u["global_uncertainty_envelope"] == [v+7 for v in u["uncertainty_envelope"]]
    assert "tdt_absent_mms_only_limited_coverage_no_asr_backfill" in result["warnings"]


@pytest.mark.parametrize("text", ["", " \n\t", "Übermaß, не/нет! 2026.", "ein "*1000])
def test_format_unicode_empty_numbers_long_no_truncation(audio_request, text):
    request = audio_request
    request["sources"][0].update(text=text, source_text_sha256=text_hash(text))
    result = run(request, RESOURCES, Fake)["sources"][0]
    assert result["text"] == text
    assert "".join(r["text"] for r in result["format_refs"]) == text
    for r in result["format_refs"]:
        a, b = r["byte_range"]
        assert text.encode()[a:b].decode() == r["text"]
    assert len(result["units"]) == len(lexical(text))


@pytest.mark.parametrize("change", ["hash", "window", "duplicate", "zero_sources"])
def test_invalid_request(audio_request, change):
    request = audio_request
    if change == "hash":
        request["sources"][0]["source_text_sha256"] = "0"*64
    elif change == "window":
        request["audio"]["global_window"] = [1, 3]
    elif change == "duplicate":
        request["sources"] *= 2
    else:
        request["sources"] = []
    with pytest.raises(AlignmentError):
        run(request, RESOURCES, Fake)


def all_paths(a, b):
    paths = set()
    def visit(i, j, pairs):
        paths.add(tuple(pairs))
        for x in range(i, len(a)):
            for y in range(j, len(b)):
                if a[x] == b[y]:
                    visit(x+1, y+1, pairs+[(x, y)])
    visit(0, 0, [])
    best = max(map(len, paths))
    optimal = [set(p) for p in paths if len(p) == best]
    return dict(set.intersection(*optimal)), {i for path in optimal for i, _ in path}


def test_all_optimal_lcs_exhaustive():
    sequences = [p for n in range(5) for p in itertools.product("ab", repeat=n)]
    for a in sequences:
        for b in sequences:
            assert forced_lcs(a, b) == all_paths(a, b)


@pytest.mark.parametrize("spoken,target", [
    ("ein", "kein"), ("unabhangige", "abhangige"), ("abhangige", "unabhangige"),
    ("ein", "nicht"), ("net", "ne"), ("ne", "net"), ("net", "nenet"),
])
def test_short_identity_controls(spoken, target):
    greedy = [{"character": c, "frames": [10+i, 11+i]} for i, c in enumerate(spoken)]
    first = 10+spoken.find(target) if target in spoken else 10
    proposed, reasons = gate([{"text": target}], [row(target, first)], greedy, [],
                             [{"start": 0, "end": 2}], 2, -4.68, 10000)
    assert proposed == [None]
    assert reasons[0]


@pytest.mark.parametrize("spoken,spoken_chars,target,target_chars", [
    ("нет", "net", "не", "ne"), ("не", "ne", "нет", "net"),
    ("безопасный", "bezopasnyi", "опасный", "opasnyi")])
def test_russian_literal_and_morph_prefix_controls(spoken, spoken_chars, target, target_chars):
    first = 10+spoken_chars.find(target_chars) if target_chars in spoken_chars else 10
    proposals, reasons = gate([{"text": target}], [row(target_chars, first)],
        [{"character": c, "frames": [10+i, 11+i]} for i, c in enumerate(spoken_chars)],
        [{"text": spoken, "anchors": [0.22]}], [{"start": 0, "end": 2}], 2, -4.68, 10000)
    assert proposals == [None] and reasons[0]


def test_unsupported_missing_tdt_never_calls_optional_dtw(audio_request):
    class NoRecognition(Fake):
        def dtw(self, text, language):
            raise AssertionError("legacy input must not backfill ASR")
    result = run(audio_request, {**RESOURCES, "whisper": {"configured": True}}, NoRecognition)
    assert result["metrics"]["recognition_calls"] == 0


def test_tdt_ambiguity_score_and_real_temporal_intersection():
    greedy = [{"character": "x", "frames": [10, 11]}]
    units = [{"text": "ein"}, {"text": "ein"}]
    evidence = [row("ein"), row("ein", 20)]
    observed = [{"text": "ein", "anchors": [0.22]}]
    proposals, _ = gate(units, evidence, greedy, observed, [{"start": 0, "end": 2}], 2, -4.68, 10000)
    assert proposals == [None, None]
    for anchors, scores in [([0.8], [0.9]*3), ([0.22], [0.0001]*3)]:
        candidate = row("ein")
        candidate["scores"] = scores
        proposals, _ = gate([{"text": "ein"}], [candidate], greedy,
                            [{"text": "ein", "anchors": anchors}],
                            [{"start": 0, "end": 2}], 2, -4.68, 10000)
        assert proposals == [None]


def test_envelope_not_shrunk_by_vad():
    proposed, _ = gate([{"text": "ein"}], [row("ein")],
                      [{"character": c, "frames": [10+i, 11+i]} for i, c in enumerate("ein")],
                      [{"text": "ein", "anchors": [0.1, 0.22]}],
                      [{"start": 0.22, "end": 0.24}], 2, -4.68, 10000)
    assert proposed[0]["uncertainty_envelope"] == [0.1, 0.265]
    assert proposed[0]["speech_support_regions"] == [{"start": 0.22, "end": 0.24}]


def metadata(request):
    return {"schema_version": 1, "kind": "tdt_token_emission_anchors",
            "token_text_mapping": {"status": "unsupported", "range_unit": "utf8_bytes"},
            "source_text_sha256": text_hash("ein"),
            "audio": {"sha256": request["audio"]["sha256"], "sample_rate": 16000, "duration_seconds": 2},
            "coordinates": {"unit": "seconds", "origin": "input_wav_start", "window_start": 0, "window_end": 2},
            "tokens": [{"token": " ein", "emission_seconds": 0.22, "text_byte_range": None}]}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 3])
def test_invalid_tdt_anchors(audio_request, value):
    request = audio_request
    data = metadata(request)
    data["tokens"][0]["emission_seconds"] = value
    with pytest.raises(AlignmentError):
        tdt_words(data, "ein", request["audio"]["sha256"], 2)


def test_tdt_reconstruction_exact_and_unsupported(audio_request):
    request = audio_request
    data = metadata(request)
    words, warning = tdt_words(data, "ein", request["audio"]["sha256"], 2)
    assert words == [{"text": "ein", "anchors": [0.22]}] and warning is None
    data["tokens"][0]["token"] = "kein"
    assert tdt_words(data, "ein", request["audio"]["sha256"], 2)[1]


def test_atomic_full_name_unowned_partial_and_cancel(tmp_path, monkeypatch):
    path = tmp_path/"..alignment.json"
    partial = Path(str(path)+".partial")
    partial.write_text("other owner")
    with pytest.raises(FileExistsError):
        atomic_write(path, {})
    assert partial.read_text() == "other owner"
    partial.unlink()
    def interrupted(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr("alignment.worker.os.fsync", interrupted)
    with pytest.raises(KeyboardInterrupt):
        atomic_write(path, {"text": "не"})
    assert not partial.exists() and not path.exists()


def test_backend_missing_units_explicit(audio_request):
    request = audio_request
    class Bad(Fake):
        def align(self, units, language):
            return []
    with pytest.raises(AlignmentError, match="omitted"):
        run(request, RESOURCES, Bad)


def test_requested_corrupt_companion_fails_before_encoder(audio_request, tmp_path):
    request = audio_request
    path = tmp_path/"bad.alignment.json"
    path.write_text("{}")
    request["tdt"] = {"path": str(path), "sha256": digest(path), "source_text": "ein"}
    Fake.encodes = 0
    with pytest.raises(AlignmentError):
        run(request, RESOURCES, Fake)
    assert Fake.encodes == 0


@pytest.mark.parametrize("bad", [float("nan"), [9, 8], [90, 91]])
def test_invalid_backend_coordinates(audio_request, bad):
    request = audio_request
    class Bad(Fake):
        def align(self, units, language):
            data = row("ein")
            data.update(unit_byte_range=units[0]["byte_range"], source_unit_text=units[0]["text"])
            if isinstance(bad, list):
                data["frames"][0] = bad
            else:
                data["scores"][0] = bad
            return [data]
    with pytest.raises(AlignmentError):
        run(request, RESOURCES, Bad)


def test_clean_stdout_and_cli_cancellation(audio_request, tmp_path, monkeypatch, capsys):
    request = audio_request
    from alignment import worker
    request_path, resources_path = tmp_path/"request.json", tmp_path/"resources.json"
    request_path.write_text(json.dumps(request))
    resources_path.write_text(json.dumps(RESOURCES))
    output = tmp_path/"result.alignment.json"
    monkeypatch.setattr("sys.argv", ["worker", "--request", str(request_path),
                                   "--resources", str(resources_path), "--output", str(output)])
    def invoke(*args):
        print("backend diagnostic")
        return run(request, RESOURCES, Fake)
    monkeypatch.setattr(worker, "run", invoke)
    # Use the original function inside the fake command.
    assert worker.main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["schema_version"] == 1
    assert "backend diagnostic" in captured.err
    def cancel(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(worker, "run", cancel)
    assert worker.main() == 130
    assert capsys.readouterr().out == ""


def test_source_extras_not_silently_forwarded(audio_request):
    audio_request["sources"][0]["actor"] = "invented"
    with pytest.raises(AlignmentError):
        run(audio_request, RESOURCES, Fake)


def test_local_manifest_and_artifact_hash_validation_without_weights(tmp_path):
    directory = tmp_path/"model"
    directory.mkdir()
    files = {}
    for name in ["model.bin", "tokenizer.json", "config.json"]:
        path = directory/name
        path.write_bytes(b"offline fake artifact")
        files[name] = digest(path)
    manifest = directory/".manifest.json"
    manifest.write_text(json.dumps({"files": files, "revision": "r1"}))
    backend = LocalBackend.__new__(LocalBackend)
    backend.resources = {"runtime_packages": {"ctranslate2": "test"}}
    backend.whisper_resource = {"directory": str(directory), "files": files,
        "revision": "r1", "license": "test",
        "manifest": {"path": str(manifest), "sha256": digest(manifest)}}
    backend._verify_whisper()
    backend.whisper_resource["revision"] = "r2"
    with pytest.raises(AlignmentError, match="manifest"):
        backend._verify_whisper()
    (directory/"model.bin").write_bytes(b"corrupt")
    with pytest.raises(AlignmentError, match="hash"):
        artifact({"path": str(directory/"model.bin"), "sha256": files["model.bin"]})


def test_fallback_only_for_needed_tdt_units_preserves_envelope(audio_request, tmp_path):
    model_manifest = tmp_path/"model.manifest.json"
    model_manifest.write_text("{}")
    data = metadata(audio_request)
    data["model"] = {"repo": "opaque", "revision": "r1", "artifact_manifest_sha256": digest(model_manifest)}
    path = tmp_path/"tdt.alignment.json"
    path.write_text(json.dumps(data))
    audio_request["tdt"] = {"path": str(path), "sha256": digest(path), "source_text": "ein",
        "model_manifest": {"path": str(model_manifest), "sha256": digest(model_manifest)},
        "source_id": "other-opaque-source"}
    class Fallback(Fake):
        calls = 0
        def align(self, units, language):
            return [{"romanized": "", "frames": [], "scores": [], "reason": "unsupported",
                     "unit_byte_range": u["byte_range"], "source_unit_text": u["text"]} for u in units]
        def dtw(self, text, language):
            Fallback.calls += 1
            assert text == "ein" and language == "de"
            return ([{"text": "ein", "start": 0.1, "end": 0.3}],
                    [{"text": "ein", "start": 0.2, "end": 0.4}])
    result = run(audio_request, {**RESOURCES, "whisper": {"configured": True}}, Fallback)
    u = result["sources"][0]["units"][0]
    assert Fallback.calls == 1 and u["uncertainty_envelope"] == [0.1, 0.4]
    assert u["candidate_proposals"][0]["quality"]["tdt_self_consistency"] is False
    assert u["word_start"] is u["word_end"] is None


@pytest.fixture
def range_request(audio_request, tmp_path):
    audio = audio_request["audio"]
    with wave.open(audio["path"], "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0"*64000)
    audio.update(sha256=digest(audio["path"]), local_window=[0, 2], global_window=[9, 11], global_offset=9)
    text = "да ein!"
    source_path = tmp_path/"canonical.json"
    source_path.write_text(json.dumps({"text": text, "language": "de"}), encoding="utf-8")
    manifest = tmp_path/"model.json"
    manifest.write_text("{}")
    metadata_path = tmp_path/"tdt.json"
    metadata = {"schema_version": 1, "kind": "tdt_token_emission_anchors",
                "source_text_sha256": text_hash(text),
                "audio": {"sha256": audio["sha256"], "sample_rate": 16000, "duration_seconds": 4},
                "coordinates": {"unit": "seconds", "origin": "input_wav_start",
                                "window_start": 0, "window_end": 4, "global_offset": 7},
                "model": {"repo": "pinned", "revision": "revision", "artifact_manifest_sha256": digest(manifest)},
                "token_text_mapping": {"status": "exact", "range_unit": "utf8_bytes"},
                "tokens": [{"token": "да ", "text_byte_range": [0, 5], "emission_seconds": 0.1},
                           {"token": "ein!", "text_byte_range": [5, 9], "emission_seconds": 2.25}]}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    audio_request["schema_version"] = 3
    audio_request["sources"][0].update(text="ein!", source_text_sha256=text_hash("ein!"))
    audio_request["tdt"] = {"path": str(metadata_path), "sha256": digest(metadata_path),
                            "source_id": "arbitrary", "model_manifest": {"path": str(manifest), "sha256": digest(manifest)}}
    audio_request["selection"] = {"source_id": "arbitrary", "source_chunk_index": 0,
                                  "source_path": str(source_path), "source_artifact_sha256": digest(source_path),
                                  "full_source_text_sha256": text_hash(text), "text_byte_range": [5, 9],
                                  "source_audio_sha256": audio["sha256"], "source_audio_duration": 4,
                                  "source_audio_global_offset": 7, "sample_range": [32000, 64000],
                                  "tdt_sha256": digest(metadata_path)}
    return audio_request


def test_range_uses_bounded_samples_and_original_full_source_identity(range_request):
    class Bounded(Fake):
        def encode(self, samples, sha, window, range_identity=None):
            assert len(samples) == 64000
            assert sha == range_request["selection"]["source_audio_sha256"]
            assert range_identity[1] == (32000, 64000)
            return super().encode(samples, sha, window, range_identity=range_identity)
    result = run(range_request, RESOURCES, Bounded)
    assert result["schema_version"] == 3
    assert result["selection"] == range_request["selection"]
    source = result["sources"][0]
    assert "".join(ref["text"] for ref in source["format_refs"]) == "ein!"
    unit = source["units"][0]
    assert unit["word_start"] is unit["word_end"] is None
    assert unit["candidate_proposals"][0]["evidence"]["tdt_source_text_sha256"] == text_hash("да ein!")
    assert unit["candidate_proposals"][0]["quality"]["tdt_forced_anchors"] == [0.25]


@pytest.fixture
def decimal_boundary_range_request(range_request):
    # Public synthetic text with the failing 28-second crop's numeric geometry.
    first, last = 16102400, 16550400
    full_frames = last + 16000
    request = range_request
    audio = request["audio"]
    with wave.open(audio["path"], "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * full_frames)
    duration = (last - first) / 16000
    offset = request["selection"]["source_audio_global_offset"] + first / 16000
    audio.update(sha256=digest(audio["path"]), local_window=[0, duration],
                 global_offset=offset, global_window=[offset, offset + duration])
    path = Path(request["tdt"]["path"])
    data = json.loads(path.read_text())
    data["audio"].update(sha256=audio["sha256"], duration_seconds=full_frames / 16000)
    data["coordinates"]["window_end"] = full_frames / 16000
    data["tokens"][1:] = [
        {"token": "e", "text_byte_range": [5, 6], "emission_seconds": 1006.4},
        {"token": "i", "text_byte_range": [6, 7], "emission_seconds": 1006.62003125},
        {"token": "n!", "text_byte_range": [7, 9], "emission_seconds": 1034.4},
    ]
    path.write_text(json.dumps(data), encoding="utf-8")
    request["tdt"]["sha256"] = digest(path)
    request["selection"].update(source_audio_sha256=audio["sha256"],
                                source_audio_duration=full_frames / 16000,
                                sample_range=[first, last], tdt_sha256=digest(path))
    return request


def test_range_decimal_sample_boundaries_have_exact_local_geometry(decimal_boundary_range_request):
    request = decimal_boundary_range_request
    assert 1034.4 - 1006.4 > 28  # Old subtraction escaped the unchanged strict gate.
    result = run(request, RESOURCES, Fake)
    unit = result["sources"][0]["units"][0]
    candidate = unit["candidate_proposals"][0]
    assert candidate["quality"]["tdt_forced_anchors"] == [0.0, 1006.62003125 - 1006.4, 28.0]
    assert unit["uncertainty_envelope"] == [0.0, 28.0]
    assert unit["global_uncertainty_envelope"] == request["audio"]["global_window"]
    assert unit["speech_support_regions"] == [{"start": 0.2, "end": 0.265}]
    assert unit["word_start"] is unit["word_end"] is None
    assert result["selection"] == request["selection"]
    assert candidate["evidence"]["tdt_source_text_sha256"] == request["selection"]["full_source_text_sha256"]


def test_range_nonboundary_anchors_remain_bitwise_unchanged(decimal_boundary_range_request):
    request = decimal_boundary_range_request
    path = Path(request["tdt"]["path"])
    data = json.loads(path.read_text())
    anchors = [1006.4000625, 1006.62003125, 1034.3999375]
    for token, anchor in zip(data["tokens"][1:], anchors, strict=True):
        token["emission_seconds"] = anchor
    path.write_text(json.dumps(data), encoding="utf-8")
    request["tdt"]["sha256"] = request["selection"]["tdt_sha256"] = digest(path)
    unit = run(request, RESOURCES, Fake)["sources"][0]["units"][0]
    expected = [point - 1006.4 for point in anchors]
    assert unit["candidate_proposals"][0]["quality"]["tdt_forced_anchors"] == expected
    assert unit["uncertainty_envelope"] == [expected[0], expected[-1]]


@pytest.mark.parametrize("index,anchor", [(1, 1006.3999375), (3, 1034.4000625)])
def test_range_boundary_fix_does_not_admit_outside_source_anchors(
        decimal_boundary_range_request, index, anchor):
    request = decimal_boundary_range_request
    path = Path(request["tdt"]["path"])
    data = json.loads(path.read_text())
    data["tokens"][index]["emission_seconds"] = anchor
    path.write_text(json.dumps(data), encoding="utf-8")
    request["tdt"]["sha256"] = request["selection"]["tdt_sha256"] = digest(path)
    def no_backend(*args):
        pytest.fail("outside source anchors must fail before loading models")
    with pytest.raises(AlignmentError, match="missing/outside original emission anchors"):
        run(request, RESOURCES, no_backend)



@pytest.mark.parametrize("field,value", [
    ("text_byte_range", [1, 9]), ("text_byte_range", [6, 9]),
    ("sample_range", [32001, 64000]), ("sample_range", [32000, 64001]),
    ("source_audio_global_offset", 0), ("source_audio_sha256", "0"*64),
    ("source_audio_duration", 2), ("full_source_text_sha256", "0"*64),
    ("source_id", "foreign"), ("tdt_sha256", "0"*64),
])
def test_range_rejects_mutated_source_sample_and_origin(range_request, field, value):
    range_request["selection"][field] = value
    with pytest.raises(AlignmentError):
        run(range_request, RESOURCES, Fake)


def test_range_artifact_mutation_is_not_hidden_by_batch_capture(range_request):
    captured = {}
    run(range_request, RESOURCES, Fake, captured)
    source = Path(range_request["selection"]["source_path"])
    source.write_text(json.dumps({"text": "да kein!", "language": "de"}), encoding="utf-8")
    with pytest.raises(AlignmentError, match="changed"):
        run(range_request, RESOURCES, Fake, captured)


def test_range_cannot_masquerade_as_legacy_schema(range_request):
    range_request["schema_version"] = 1
    with pytest.raises(AlignmentError, match="schema three"):
        run(range_request, RESOURCES, Fake)


def test_range_batch_rejects_duplicate_source_bytes_before_model_loading(range_request, tmp_path):
    batch = {"schema_version": 2, "resources": RESOURCES, "requests": [
        {"key": "0", "request": range_request, "output": str(tmp_path/"first.json")},
        {"key": "1", "request": range_request, "output": str(tmp_path/"second.json")}]}
    with pytest.raises(AlignmentError, match="overlap or duplicate"):
        list(process_batch(batch, Fake))


def test_range_batch_cannot_overwrite_full_canonical_source(range_request):
    batch = {"schema_version": 2, "resources": RESOURCES, "requests": [
        {"key": "0", "request": range_request, "output": range_request["selection"]["source_path"]}]}
    with pytest.raises(AlignmentError, match="overwrite"):
        list(process_batch(batch, Fake))
