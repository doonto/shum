from __future__ import annotations

import argparse
from bisect import bisect_left
import contextlib
from decimal import Decimal
import json
import os
from pathlib import Path
import signal
import sys
import time
import wave

from .backends import LocalBackend, artifact, digest
from .core import (AlignmentError, gate, interval, lexical, merge_regions, number,
                   references, speech_intersections, tdt_words, text_hash, forced_lcs, xlsr_gate,
                   Profile, measured, profile_span, profile_count)


_MMS_REJECTION_CODES = frozenset({
    "below_frozen_ctc_absence_boundary",
    "no_forced_complete_identity_or_tdt_temporal_match",
    "boundaryless_ctc_partial_or_extra_neighbors",
    "no_independent_speech_support",
    "no_ctc_support",
    "language_not_configured",
    "unsupported_or_empty_romanization",
    "insufficient_ctc_frames_for_supplied_text",
})


def count_initial_reasons(phase, indices, initial_reasons):
    """Count reason incidences, not disjoint units; never serialize source content."""
    for index in indices:
        codes = {code if code in _MMS_REJECTION_CODES else "other_mms_rejection"
                 for code in initial_reasons[index]}
        for code in codes:
            profile_count(f"{phase}_mms_reason:{code}", 1)
        if not codes:
            profile_count(f"{phase}_mms_reason:no_initial_mms_rejection", 1)


@measured("json_read")
def load_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source, parse_constant=lambda value: (_ for _ in ()).throw(
            AlignmentError(f"nonfinite JSON constant: {value}")))

def captured_artifact(resource, captured):
    key = (resource.get("path"), resource.get("sha256"))
    if key not in captured:
        path = artifact(resource)
        stat = path.stat()
        captured[key] = (path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns), None)
    path, previous, value = captured[key]
    stat = path.stat()
    if path.is_symlink() or (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != previous:
        raise AlignmentError("captured source artifact changed")
    return path


def captured_json(resource, captured):
    path = captured_artifact(resource, captured)
    key = (resource.get("path"), resource.get("sha256"))
    _, previous, value = captured[key]
    if value is None:
        value = load_json(path)
        captured[key] = (path, previous, value)
    return value



@measured("window")
def run(request, resources, factory=LocalBackend, captured=None):
    if not isinstance(request, dict) or not isinstance(resources, dict):
        raise AlignmentError("request/resources must be objects")
    schema = request.get("schema_version")
    if (type(schema) is not int or schema not in (1, 3)
            or type(resources.get("schema_version")) is not int or resources.get("schema_version") != 1):
        raise AlignmentError("request schema_version must be 1 or 3; resources must be 1")
    captured = {} if captured is None else captured
    selection = request.get("selection")
    if (schema == 1 and selection is not None) or (schema == 3 and not isinstance(selection, dict)):
        raise AlignmentError("range selection is required only for schema three")
    audio = request.get("audio", {})
    path = captured_artifact(audio, captured) if selection is not None else artifact(audio)
    with profile_span("audio_read"):
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise AlignmentError("audio must be mono PCM16 16kHz WAV")
            full_frames = wav.getnframes()
            if selection is not None:
                expected_fields = {"source_id", "source_chunk_index", "source_path", "source_artifact_sha256",
                                   "full_source_text_sha256", "text_byte_range", "source_audio_sha256",
                                   "source_audio_duration", "source_audio_global_offset", "sample_range", "tdt_sha256"}
                bounds = selection.get("sample_range")
                if (set(selection) != expected_fields or not isinstance(bounds, list) or len(bounds) != 2
                        or any(type(v) is not int for v in bounds) or not 0 <= bounds[0] < bounds[1] <= full_frames
                        or selection["source_audio_sha256"] != audio.get("sha256")
                        or number(selection["source_audio_duration"], "source duration") != full_frames/16000
                        or number(selection["source_audio_global_offset"], "source origin") < 0
                        or audio.get("global_offset") != selection["source_audio_global_offset"]+bounds[0]/16000):
                    raise AlignmentError("invalid source audio/sample range/origin identity")
                wav.setpos(bounds[0])
                frames = bounds[1]-bounds[0]
            else:
                frames = full_frames
            samples = wav.readframes(frames)
    duration = frames/16000
    if frames < 400 or len(samples) != frames*2:
        raise AlignmentError("audio too short or truncated")
    window = audio.get("local_window")
    if (window != [0, duration] or any(number(v, "local window") != expected
                                     for v, expected in zip(window, [0, duration]))):
        raise AlignmentError("local_window must describe the whole input WAV")
    offset = number(audio.get("global_offset"), "global_offset")
    if offset < 0 or audio.get("global_window") != [offset, offset+duration]:
        raise AlignmentError("global_window does not match local window/offset")
    for value in audio["global_window"]:
        number(value, "global window")
    limits = {"threads": 6, "min_available_bytes": 4*1024**3,
              "max_audio_seconds": 30, "max_lcs_cells": 1_000_000,
              **resources.get("limits", {})}
    if (type(limits["threads"]) is not int or not 1 <= limits["threads"] <= 6
            or type(limits["min_available_bytes"]) is not int or limits["min_available_bytes"] < 4*1024**3
            or type(limits["max_lcs_cells"]) is not int or not 1 <= limits["max_lcs_cells"] <= 4_000_000
            or not 0 < number(limits["max_audio_seconds"], "max_audio_seconds") <= 300
            or duration > limits["max_audio_seconds"]):
        raise AlignmentError("invalid CPU/memory/audio/LCS limits")
    sources = request.get("sources")
    if not isinstance(sources, list) or not sources:
        raise AlignmentError("sources must be a positive-length array")
    seen = set()
    for source in sources:
        if (not isinstance(source, dict) or not isinstance(source.get("source_id"), str)
                or set(source) != {"source_id", "source_text_sha256", "text", "language"}
                or not source["source_id"] or source["source_id"] in seen
                or not isinstance(source.get("text"), str)
                or source.get("source_text_sha256") != text_hash(source["text"])
                or not isinstance(source.get("language"), str) or not source["language"]):
            raise AlignmentError("invalid or duplicate canonical source identity/text/hash/language")
        seen.add(source["source_id"])
    full_text = None
    if selection is not None:
        if (len(sources) != 1 or sources[0]["source_id"] != selection["source_id"]
                or type(selection["source_chunk_index"]) is not int or selection["source_chunk_index"] < 0):
            raise AlignmentError("range source identity mismatch")
        canonical = captured_json({"path": selection["source_path"],
                                   "sha256": selection["source_artifact_sha256"]}, captured)
        full_text = canonical.get("text")
        if canonical.get("language") not in (None, "unknown", sources[0]["language"]):
            raise AlignmentError("range source language differs from canonical source")
        bounds = selection["text_byte_range"]
        mapping_key = ("source_mapping", selection["source_artifact_sha256"])
        if mapping_key not in captured:
            if not isinstance(full_text, str):
                raise AlignmentError("invalid full canonical source text")
            refs = references(full_text)
            full_units = [r for r in refs if r["kind"] == "lexical"]
            encoded = full_text.encode()
            captured[mapping_key] = (encoded, {0, len(encoded)} |
                                     {v for r in refs for v in r["byte_range"]}, full_units,
                                     [r["byte_range"][0] for r in full_units], text_hash(full_text))
        encoded, boundaries, full_units, unit_starts, full_hash = captured[mapping_key]
        if (full_hash != selection["full_source_text_sha256"] or not isinstance(bounds, list) or len(bounds) != 2
                or any(type(v) is not int for v in bounds) or not 0 <= bounds[0] < bounds[1] <= len(encoded)):
            raise AlignmentError("invalid full canonical source hash/range")
        try:
            selected = encoded[bounds[0]:bounds[1]].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AlignmentError("canonical source range splits UTF8") from exc
        if selected != sources[0]["text"]:
            raise AlignmentError("canonical source slice mutated")
        if any(boundary not in boundaries for boundary in bounds):
            raise AlignmentError("canonical source range splits a text unit")
    warnings, observed = [], []
    companion = request.get("tdt")
    if selection is not None and companion is None:
        raise AlignmentError("range selection requires its original TDT companion")
    if companion is None:
        warnings.append("tdt_absent_mms_xlsr_limited_coverage_no_asr_backfill"
                        if resources.get("xlsr") is not None else
                        "tdt_absent_mms_only_limited_coverage_no_asr_backfill")
    else:
        with profile_span("tdt_read"):
            metadata = (captured_json(companion, captured) if selection is not None else load_json(artifact(companion)))
        if not isinstance(metadata, dict) or not isinstance(metadata.get("model"), dict):
            raise AlignmentError("TDT companion/model must be objects")
        source_text = full_text if selection is not None else companion.get("source_text")
        if not isinstance(source_text, str):
            raise AlignmentError("requested TDT companion needs its original source_text")
        origin = companion.get("source_id")
        if origin is not None and (not isinstance(origin, str) or not origin):
            raise AlignmentError("TDT source_id must be an opaque nonempty identity")
        for source in sources:
            if selection is None and origin == source["source_id"] and source["source_text_sha256"] != text_hash(source_text):
                raise AlignmentError("TDT source identity conflicts with canonical content")
        model = metadata.get("model", {})
        if not model.get("repo") or not model.get("revision") or not model.get("artifact_manifest_sha256"):
            raise AlignmentError("TDT model provenance missing")
        manifest_path = (captured_artifact(companion.get("model_manifest"), captured)
                         if selection is not None else artifact(companion.get("model_manifest")))
        if companion["model_manifest"]["sha256"] != model["artifact_manifest_sha256"]:
            raise AlignmentError("TDT companion model-manifest identity mismatch")
        global_coordinate = metadata.get("coordinates", {}).get("global_offset")
        source_offset = selection["source_audio_global_offset"] if selection is not None else offset
        if selection is not None and number(0 if global_coordinate is None else global_coordinate, "TDT source origin") != source_offset:
            raise AlignmentError("TDT source sample origin differs from selection")
        if global_coordinate is not None and number(global_coordinate, "TDT global offset") != source_offset:
            raise AlignmentError("TDT global offset disagrees with request")
        source_hash = selection["full_source_text_sha256"] if selection is not None else text_hash(source_text)
        observed_key = ("tdt_words", companion["sha256"], source_hash, audio["sha256"], full_frames)
        if selection is not None and observed_key in captured:
            observed, warning = captured[observed_key]
        else:
            observed, warning = tdt_words(metadata, source_text, audio["sha256"], full_frames/16000)
            if selection is not None:
                captured[observed_key] = (observed, warning)
        if selection is not None:
            if (companion.get("sha256") != selection["tdt_sha256"] or origin != selection["source_id"]
                    or metadata.get("token_text_mapping", {}).get("status") != "exact"):
                raise AlignmentError("range selection requires exact original TDT anchors/identity")
            lo, hi = selection["text_byte_range"]
            chosen = observed[bisect_left(unit_starts, lo):bisect_left(unit_starts, hi)]
            start, end = [v/16000 for v in selection["sample_range"]]
            if (len(chosen) != len(lexical(sources[0]["text"])) or
                    any(not row["anchors"] or any(not start <= p <= end for p in row["anchors"]) for row in chosen)):
                raise AlignmentError("range selection has missing/outside original emission anchors")
            # Source sample boundaries have exact local identities. Subtracting
            # rounded absolute floats can move a crop-end anchor past duration.
            sample_bounds = [Decimal(sample) / 16000 for sample in selection["sample_range"]]
            def local_anchor(point):
                exact_point = Decimal(str(point))
                if exact_point == sample_bounds[0]:
                    return 0.0
                if exact_point == sample_bounds[1]:
                    return duration
                return point - start
            observed = [{"text": row["text"], "anchors": [local_anchor(p) for p in row["anchors"]]}
                        for row in chosen]
        if warning:
            warnings.append(warning)
    if not resources.get("whisper"):
        warnings.append("optional_whisper_absent_no_dtw_backfill")
    if selection is not None:
        whisper_cache = (resources.get("whisper") or {}).get("encoder_artifact")
        if whisper_cache is not None and (whisper_cache.get("source_sample_range") != selection["sample_range"]
                                          or whisper_cache.get("source_audio_sha256") != selection["source_audio_sha256"]):
            raise AlignmentError("Whisper encoder cache does not identify the selected original samples")
    backend = factory(resources, limits)
    if selection is None:
        greedy, speech = backend.encode(samples, audio["sha256"], window)
    else:
        identity = (selection["source_audio_sha256"], tuple(selection["sample_range"]),
                    selection["source_audio_global_offset"], selection["source_audio_duration"],
                    tuple(audio["global_window"]))
        greedy, speech = backend.encode(samples, audio["sha256"], window, range_identity=identity)
    previous = -1
    for region in speech:
        lo, hi = interval([region["start"], region["end"]], duration, "VAD support")
        if lo < previous:
            raise AlignmentError("VAD support unordered or overlapping")
        previous = hi
    maximum_frame = (frames-400)//320+1
    previous = -1
    for row in greedy:
        bounds = row.get("frames")
        if (not isinstance(row.get("character"), str) or len(row["character"]) != 1
                or not isinstance(bounds, list) or len(bounds) != 2
                or any(type(v) is not int for v in bounds)
                or not 0 <= bounds[0] < bounds[1] <= maximum_frame or bounds[0] < previous):
            raise AlignmentError("invalid MMS greedy frame/character evidence")
        previous = bounds[1]
    result = {"schema_version": schema, "kind": "canonical_acoustic_support",
              "audio": audio, "warnings": warnings, "sources": [],
              "coordinates": {"unit": "seconds", "origin": "input_wav_start", "global_offset": offset},
              "presenceUnverified": True, "certified_word_timing_count": 0}
    if selection is not None:
        result["selection"] = selection
    for source in sources:
        with profile_span("text_units"):
            units = lexical(source["text"])
        profile_count("sources", 1)
        profile_count("lexical_units", len(units))
        evidence = backend.align(units, source["language"])
        for unit, row in zip(units, evidence):
            if row.get("unit_byte_range") != unit["byte_range"] or row.get("source_unit_text") != unit["text"]:
                raise AlignmentError("MMS backend changed or reordered canonical unit references")
            for bounds in row.get("frames", []):
                if bounds[1] > maximum_frame:
                    raise AlignmentError("MMS character frames outside audio window")
        proposals, reasons = gate(units, evidence, greedy, observed, speech, duration,
                                  number(resources.get("score_boundary"), "score boundary"),
                                  limits["max_lcs_cells"])
        initial_reasons = tuple(tuple(row) for row in reasons)
        initial_unsupported = [i for i, proposal in enumerate(proposals) if proposal is None]
        profile_count("initial_unsupported_units", len(initial_unsupported))
        count_initial_reasons("initial_unsupported", initial_unsupported, initial_reasons)
        profile_count("mms_unresolved_units", sum(p is None for p in proposals))
        tdt_pairs, _ = forced_lcs([u["text"].casefold() for u in units],
                                 [u["text"] for u in observed], limits["max_lcs_cells"])
        if any(p is None and i in tdt_pairs for i, p in enumerate(proposals)) and resources.get("whisper"):
            raw, post = backend.dtw(source["text"], source["language"])
            expected = [u["text"].casefold() for u in units]
            if expected != [u["text"].casefold() for u in raw] or expected != [u["text"].casefold() for u in post]:
                raise AlignmentError("Whisper omitted/invented/reordered canonical lexical units")
            for i, (before, after) in enumerate(zip(raw, post, strict=True)):
                before_bounds = [number(before["start"], "raw DTW"), number(before["end"], "raw DTW")]
                after_bounds = [number(after["start"], "post DTW"), number(after["end"], "post DTW")]
                for bounds in (before_bounds, after_bounds):
                    if not 0 <= bounds[0] <= bounds[1] <= duration:
                        raise AlignmentError("DTW bounds outside window or unordered")
                if proposals[i] is not None or i not in tdt_pairs:
                    continue
                if before_bounds[0] == before_bounds[1] or after_bounds[0] == after_bounds[1]:
                    reasons[i].append("dtw_zero_duration_not_supported")
                    continue
                envelope = [min(before_bounds[0], after_bounds[0]), max(before_bounds[1], after_bounds[1])]
                points = observed[tdt_pairs[i]]["anchors"]
                regions = speech_intersections(envelope, speech)
                if points and all(envelope[0] <= p <= envelope[1]
                                  and any(r["start"] <= p <= r["end"] for r in regions) for p in points):
                    proposals[i] = {"algorithm": "whisper_dtw_tdt_vad",
                                    "speech_support_regions": regions,
                                    "uncertainty_envelope": envelope,
                                    "quality": {"presenceUnverified": True, "fullWordPresence": False,
                                                "tdt_forced_anchors": points,
                                                "raw_interval": before_bounds, "post_interval": after_bounds}}
                    reasons[i] = []
        xlsr = resources.get("xlsr")
        profile_count("pre_xlsr_unresolved_units", sum(p is None for p in proposals))
        xlsr_added = []
        if xlsr is not None and source["language"] in xlsr["languages"] and any(p is None for p in proposals):
            profile_count("xlsr_fallback_sources", 1)
            attempted = [i for i, proposal in enumerate(proposals) if proposal is None]
            profile_count("xlsr_attempted_unsupported_units", len(attempted))
            profile_count("xlsr_evaluated_units", len(units))
            count_initial_reasons("xlsr_attempted", attempted, initial_reasons)
            xlsr_evidence, xlsr_greedy = backend.xlsr_align(units)
            alternate, alternate_reasons = xlsr_gate(
                units, xlsr_evidence, xlsr_greedy, speech, duration, limits["max_lcs_cells"])
            for i, candidate in enumerate(alternate):
                if proposals[i] is None:
                    if candidate is not None:
                        proposals[i] = candidate
                        reasons[i] = []
                        profile_count("xlsr_added_before_cross_unit_gate", 1)
                        xlsr_added.append(i)
                    else:
                        reasons[i].extend(alternate_reasons[i])
        conflicts = cross_unit_conflicts(proposals)
        # Compare the immutable candidate sequence before removing either endpoint.
        for i in conflicts:
            proposals[i] = None
            reasons[i].append("cross_unit_uncertainty_envelope_regression")
        profile_count("cross_unit_rejected_units", len(conflicts))
        retained = [i for i in xlsr_added if proposals[i] is not None]
        profile_count("xlsr_additions", len(xlsr_added))
        profile_count("xlsr_final_retained_units", len(retained))
        profile_count("xlsr_final_removed_units", len(xlsr_added) - len(retained))
        count_initial_reasons("xlsr_added", xlsr_added, initial_reasons)
        count_initial_reasons("xlsr_final_retained", retained, initial_reasons)
        profile_count("final_unresolved_units", sum(p is None for p in proposals))
        profile_count("final_xlsr_units", sum(
            p is not None and p["algorithm"] == "xlsr_delimited_greedy_ctc_vad" for p in proposals))
        output = {**source, "format_refs": references(source["text"]), "units": []}
        for i, unit in enumerate(units):
            candidate = proposals[i]
            candidates = [candidate] if candidate else []
            regions = merge_regions([r for p in candidates for r in p["speech_support_regions"]])
            envelope = ([min(p["uncertainty_envelope"][0] for p in candidates),
                         max(p["uncertainty_envelope"][1] for p in candidates)] if candidates else None)
            if envelope:
                interval(envelope, duration, "proposal uncertainty envelope")
            for proposal in candidates:
                proposal["evidence"] = {
                    "source_id": source["source_id"],
                    "source_text_sha256": source["source_text_sha256"],
                    "text_byte_range": unit["byte_range"],
                    "audio_sha256": audio["sha256"],
                    "tdt_source_text_sha256": source_hash if companion else None}
                proposal["quality"]["tdt_self_consistency"] = (
                    companion["source_id"] == source["source_id"]
                    if companion and companion.get("source_id") is not None else None)
            output["units"].append({**unit, "index": i, "word_start": None, "word_end": None,
                                    "candidate_proposals": candidates, "speech_support_regions": regions,
                                    "global_speech_support_regions": [{"start": r["start"]+offset, "end": r["end"]+offset} for r in regions],
                                    "uncertainty_envelope": envelope,
                                    "global_uncertainty_envelope": [v+offset for v in envelope] if envelope else None,
                                    "quality_rejections": reasons[i], "presenceUnverified": True,
                                    "timestamp_precision": "speech_supported_unit" if candidates else "unresolved"})
        if not units:
            warnings.append(f"empty_lexical_source:{source['source_id']}")
        result["sources"].append(output)
    if selection is not None:
        for resource in (audio, companion, companion["model_manifest"],
                         {"path": selection["source_path"], "sha256": selection["source_artifact_sha256"]}):
            captured_artifact(resource, captured)
    elif digest(path) != audio["sha256"]:
        raise AlignmentError("audio changed during alignment")
    result["metrics"] = backend.metrics
    for name, value in backend.metrics.items():
        if name.endswith("_calls") and type(value) is int:
            profile_count(name, value)
    result["model_provenance"] = {k: resources.get(k) for k in ("mms", "vad", "whisper", "runtime_packages", "calibration")}
    if resources.get("xlsr") is not None:
        result["model_provenance"]["xlsr"] = resources["xlsr"]
    return result


@measured("cross_unit_gate")
def cross_unit_conflicts(proposals):
    conflicts = set()
    previous_candidates = []
    for i, candidate in enumerate(proposals):
        if candidate is None:
            continue
        envelope = candidate["uncertainty_envelope"]
        for previous_index, previous_envelope in previous_candidates:
            if envelope[0] < previous_envelope[0] or envelope[1] < previous_envelope[1]:
                conflicts.update((previous_index, i))
        previous_candidates.append((i, envelope))
    return conflicts


@measured("json_write_fsync")
def atomic_write(path, result):
    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or (path.exists() and not path.is_file()):
        raise AlignmentError("output must be an absolute regular-file destination")
    partial = Path(str(path)+".partial")
    owned = False
    try:
        with partial.open("x", encoding="utf-8") as stream:
            owned = True
            json.dump(result, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(partial, path)
        owned = False
    finally:
        if owned:
            partial.unlink(missing_ok=True)


class Session:
    """Model and captured-artifact caches that outlive one request.

    ``process_batch`` creates one session per call, so batch and single modes
    load the backend once per process. ``serve`` passes one session to every
    request, so a persistent worker loads the model once per process and still
    resets progress throttling and metrics for each request.
    """

    def __init__(self, factory=LocalBackend):
        self.factory = factory
        self.backend = None
        self.shared_limits = None
        self.captured = {}
        self.active_key = None
        self.reported = {}
        self.report_count = 0
        self.progress = None

    def begin(self, key, progress):
        self.active_key = key
        self.progress = progress
        self.reported = {}
        self.report_count = 0

    def report(self, operation):
        now = time.monotonic()
        if (operation not in self.reported
                or (self.report_count < 64 and now-self.reported[operation] >= 1)):
            self.reported[operation] = now
            self.report_count += 1
            self.progress({"event": "progress", "key": self.active_key,
                           "operation": operation})

    def shared_factory(self, resource, limits):
        if self.backend is None:
            self.backend = (self.factory(resource, limits, progress=self.report)
                            if self.progress is not None else self.factory(resource, limits))
            self.shared_limits = dict(limits)
        elif self.shared_limits != limits:
            raise AlignmentError("batch resource limits changed")
        return self.backend


def process_batch(batch, factory=LocalBackend, protected_paths=(), progress=None,
                  session=None):
    def invalid(message, key=None):
        error = AlignmentError(message)
        if key is not None:
            error.batch_key = key
        return error

    if (not isinstance(batch, dict) or set(batch) != {"schema_version", "resources", "requests"}
            or type(batch.get("schema_version")) is not int or batch["schema_version"] != 2
            or not isinstance(batch.get("requests"), list) or not batch["requests"]):
        raise AlignmentError("batch schema_version 2 requires captured resources and a positive requests array")
    resources = batch["resources"]
    if (not isinstance(resources, dict) or type(resources.get("schema_version")) is not int
            or resources["schema_version"] != 1):
        raise AlignmentError("batch resources schema_version must be 1")
    keys, outputs, inputs = set(), set(), {Path(p).resolve() for p in protected_paths}
    selected_ranges = {}

    def protect_artifacts(value):
        if isinstance(value, dict):
            path = value.get("path")
            if isinstance(path, str) and Path(path).is_absolute():
                inputs.add(Path(path).resolve())
            directory, files = value.get("directory"), value.get("files")
            if isinstance(directory, str) and Path(directory).is_absolute() and isinstance(files, dict):
                inputs.update((Path(directory)/name).resolve() for name in files)
            for nested in value.values():
                protect_artifacts(nested)
        elif isinstance(value, list):
            for nested in value:
                protect_artifacts(nested)

    protect_artifacts(resources)
    for entry in batch["requests"]:
        key = entry.get("key") if isinstance(entry, dict) else None
        if (not isinstance(entry, dict) or set(entry) != {"key", "request", "output"}
                or not isinstance(key, str) or not key or key in keys):
            raise invalid(f"invalid or duplicate batch key: {key!r}", key)
        keys.add(key)
        request = entry["request"]
        if (not isinstance(request, dict) or type(request.get("schema_version")) is not int
                or request["schema_version"] not in (1, 3)):
            raise invalid(f"batch key {key!r}: request must be an inline schema-one or range-schema-three object", key)
        protect_artifacts(request)
        if request["schema_version"] == 3:
            selection = request.get("selection")
            if not isinstance(selection, dict) or not isinstance(selection.get("source_path"), str):
                raise invalid("range request lacks its canonical source artifact", key)
            inputs.add(Path(selection["source_path"]).resolve())
            bounds = selection.get("text_byte_range")
            if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(v) is not int for v in bounds)
                    or not 0 <= bounds[0] < bounds[1]):
                raise invalid("invalid canonical source byte range", key)
            identity = json.dumps([selection.get(name) for name in
                                   ("source_id", "source_chunk_index", "source_artifact_sha256", "source_audio_sha256")])
            previous = selected_ranges.setdefault(identity, [])
            if any(lo < bounds[1] and bounds[0] < hi for lo, hi in previous):
                raise invalid("canonical source ranges overlap or duplicate", key)
            previous.append(bounds)
        value = entry["output"]
        if not isinstance(value, str) or not Path(value).is_absolute() or Path(value).is_symlink():
            raise invalid(f"batch key {key!r}: output must be an absolute regular-file path", key)
        output = Path(value)
        if (not output.parent.is_dir() or (output.exists() and not output.is_file())
                or output.resolve() in outputs):
            raise invalid(f"batch key {key!r}: invalid or duplicate output", key)
        outputs.add(output.resolve())
    if inputs & outputs:
        key = next(e["key"] for e in batch["requests"] if Path(e["output"]).resolve() in inputs)
        raise invalid("batch outputs must not overwrite audio/model/batch inputs", key)
    session = Session(factory) if session is None else session
    active_key = None

    from .core import Telemetry

    def metrics(stages):
        if progress is not None:
            try:
                progress({"event": "metrics", "key": active_key, "operations": stages})
            except (KeyboardInterrupt, ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
                exc.batch_key = active_key
                raise

    telemetry = Telemetry(metrics, session.report if progress is not None else None)
    for entry in batch["requests"]:
        active_key = entry["key"]
        session.begin(active_key, progress)
        try:
            with telemetry if progress is not None else contextlib.nullcontext():
                result = run(entry["request"], resources, session.shared_factory,
                             session.captured)
            if progress is not None:
                telemetry.audio_completed(result["audio"]["local_window"][1])
                telemetry.flush()
            atomic_write(entry["output"], result)
            yield {"key": entry["key"], "output_sha256": digest(Path(entry["output"]))}
        except (KeyboardInterrupt, ValueError, OSError, ImportError, RuntimeError, KeyError, TypeError, wave.Error) as exc:
            if progress is not None:
                telemetry.flush()
            exc.batch_key = entry["key"]
            raise


def serve(resources, resources_path=None, *, factory=None, progress=None,
          in_stream=None, out_stream=None):
    """Persistent worker: one request entry per stdin line, one response line out.

    Each line is one batch entry (``key``, ``request``, ``output``). Resources
    and limits are fixed for the process, so the backend is created by the
    first line that needs it and reused by every later line. One request fails
    without stopping the worker: its error object is written to stdout and the
    next line is served. Stdin EOF ends the worker with exit code 0.
    """
    session = Session(LocalBackend if factory is None else factory)
    in_stream = sys.stdin if in_stream is None else in_stream
    out_stream = sys.stdout if out_stream is None else out_stream
    while True:
        line = in_stream.readline()
        if not line:
            return 0
        line = line.strip()
        if not line:
            continue
        key = None
        try:
            entry = json.loads(line)
            key = entry.get("key") if isinstance(entry, dict) else None
            events = process_batch({"schema_version": 2, "resources": resources,
                                    "requests": [entry]},
                                   factory=factory,
                                   protected_paths=(resources_path,) if resources_path else (),
                                   progress=progress, session=session)
            with contextlib.redirect_stdout(sys.stderr):
                response = next(events, None)
            if response is None:
                raise AlignmentError("request produced no result")
        except KeyboardInterrupt as exc:
            failed = getattr(exc, "batch_key", key)
            out_stream.write(json.dumps({"error": "alignment_cancelled",
                                         **({"key": failed} if failed is not None else {})},
                                        ensure_ascii=False, allow_nan=False) + "\n")
            out_stream.flush()
            return 130
        except (ValueError, OSError, ImportError, RuntimeError, KeyError, TypeError,
                wave.Error) as exc:
            failed = getattr(exc, "batch_key", key)
            response = {"error": str(exc), "type": type(exc).__name__,
                        **({"key": failed} if failed is not None else {})}
            print(json.dumps(response, ensure_ascii=False), file=sys.stderr)
        out_stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
        out_stream.flush()


def main():
    parser = argparse.ArgumentParser(description="Offline actor-agnostic canonical acoustic support")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--request")
    mode.add_argument("--batch-request")
    mode.add_argument("--serve", action="store_true",
                      help="read newline-delimited {key, request, output} entries from stdin "
                           "and write one result or error line per entry")
    parser.add_argument("--resources", help="resource declarations for --request and --serve")
    parser.add_argument("--output")
    parser.add_argument("--progress-events", action="store_true",
                        help="emit flushed operational JSON events in batch and serve modes")
    parser.add_argument("--profile-output", help="new absolute metadata-only profile sidecar")
    parser.add_argument("--profile-max-windows", type=int, default=3)
    args = parser.parse_args()
    if args.batch_request and args.output:
        parser.error("--output is forbidden with --batch-request")
    if args.request and not args.output:
        parser.error("--output is required with --request")
    if args.request and not args.resources:
        parser.error("--resources is required with --request")
    if args.batch_request and args.resources:
        parser.error("--resources is forbidden with --batch-request; resources are captured in the batch")
    if args.serve and args.output:
        parser.error("--output is forbidden with --serve; every request names its own output")
    if args.serve and not args.resources:
        parser.error("--resources is required with --serve")
    if args.progress_events and not (args.batch_request or args.serve):
        parser.error("--progress-events requires --batch-request or --serve")
    if args.profile_output and args.serve:
        parser.error("--profile-output requires --request or --batch-request")
    if args.profile_output:
        destination = Path(args.profile_output)
        if not destination.is_absolute() or destination.is_symlink() or destination.exists() or not destination.parent.is_dir():
            parser.error("--profile-output must be a new absolute path with an existing parent")
        if args.output and destination.resolve() == Path(args.output).resolve():
            parser.error("--profile-output must differ from --output")
        if not 1 <= args.profile_max_windows <= 16:
            parser.error("--profile-max-windows must be between 1 and 16")
    try:
        profile = Profile(args.profile_max_windows) if args.profile_output else None
        with profile if profile else contextlib.nullcontext():
            return execute(args)
    finally:
        if args.profile_output and "profile" in locals() and profile is not None:
            atomic_write(args.profile_output, profile.report())


@measured("worker")
def execute(args):
    def cancel(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, cancel)
    active_key = None
    machine_stdout = sys.stdout

    def progress(event):
        print(json.dumps(event, ensure_ascii=False, allow_nan=False),
              file=machine_stdout, flush=True)
    try:
        if args.serve:
            with contextlib.redirect_stdout(sys.stderr):
                resources = load_json(args.resources)
            return serve(resources, args.resources,
                         progress=progress if args.progress_events else None,
                         out_stream=machine_stdout)
        if args.batch_request:
            with contextlib.redirect_stdout(sys.stderr):
                batch = load_json(args.batch_request)
                if args.profile_output and isinstance(batch, dict) and isinstance(batch.get("requests"), list):
                    if len(batch["requests"]) > args.profile_max_windows:
                        raise AlignmentError("bounded profile batch exceeds window limit")
                events = process_batch(batch,
                                       progress=progress if args.progress_events else None,
                                       protected_paths=(args.batch_request,
                                                        *([args.profile_output] if args.profile_output else [])))
            while True:
                with contextlib.redirect_stdout(sys.stderr):
                    event = next(events, None)
                if event is None:
                    break
                active_key = event["key"]
                print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
            return 0
        with contextlib.redirect_stdout(sys.stderr):
            result = run(load_json(args.request), load_json(args.resources))
            atomic_write(args.output, result)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except KeyboardInterrupt as exc:
        key = getattr(exc, "batch_key", active_key)
        print(json.dumps({"error": "alignment_cancelled", **({"key": key}
                          if key is not None else {})}), file=sys.stderr)
        return 130
    except (ValueError, OSError, ImportError, RuntimeError, KeyError, TypeError, wave.Error) as exc:
        key = getattr(exc, "batch_key", active_key)
        print(json.dumps({"error": str(exc), "type": type(exc).__name__,
                          **({"key": key} if key is not None else {})}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
