from __future__ import annotations

import hashlib
import contextlib
import contextvars
import functools
import math
from numbers import Real
import re
import resource
import time

WORDS = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*", re.UNICODE)


class AlignmentError(ValueError):
    pass


_PROFILE = contextvars.ContextVar("alignment_profile", default=None)
_TELEMETRY = contextvars.ContextVar("alignment_telemetry", default=None)


class Telemetry:
    """Operational spans independent of bounded diagnostic profiling."""

    def __init__(self, callback, operation=None):
        self.profile = Profile()
        self.callback = callback
        self.last_report = time.monotonic()
        self.reported = {}
        self.operation = operation

    def __enter__(self):
        self.token = _TELEMETRY.set(self)
        return self

    def __exit__(self, *args):
        _TELEMETRY.reset(self.token)

    @contextlib.contextmanager
    def span(self, name):
        if self.operation is not None and name in ("lcs", "mms_gate", "xlsr_gate", "cross_unit_gate"):
            self.operation(name)
        try:
            with self.profile.span(name):
                yield
        finally:
            if time.monotonic() - self.last_report >= 1.0:
                self.flush()

    def flush(self):
        self.last_report = time.monotonic()
        delta = {}
        for name, row in self.profile.stages.items():
            previous = self.reported.get(name, {})
            delta[name] = {key: max(0, value - previous.get(key, 0))
                           for key, value in row.items()}
        self.callback(delta)
        self.reported = {name: dict(row) for name, row in self.profile.stages.items()}

    def audio_completed(self, seconds):
        row = self.profile.stages["window"]
        row["audio_seconds"] = row.get("audio_seconds", 0.0) + seconds


class Profile:
    """Bounded metadata-only timings; exclusive values exclude nested spans."""

    def __init__(self, max_windows=3):
        if type(max_windows) is not int or not 1 <= max_windows <= 16:
            raise AlignmentError("profile max_windows must be between 1 and 16")
        self.max_windows = max_windows
        self.stages = {}
        self.windows = []
        self.current_window = None
        self.stack = []
        self.token = None

    def __enter__(self):
        if _PROFILE.get() is not None:
            raise AlignmentError("nested alignment profiles are not supported")
        self.token = _PROFILE.set(self)
        return self

    def __exit__(self, *args):
        _PROFILE.reset(self.token)

    def window(self):
        if len(self.windows) >= self.max_windows:
            raise AlignmentError("bounded profile window limit exceeded")
        self.windows.append({"index": len(self.windows), "counts": {}, "stages": {}})
        self.current_window = self.windows[-1]

    @contextlib.contextmanager
    def span(self, name):
        frame = [time.perf_counter(), time.process_time(), 0.0, 0.0]
        self.stack.append(frame)
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            wall = time.perf_counter() - frame[0]
            cpu = time.process_time() - frame[1]
            self.stack.pop()
            if self.stack:
                self.stack[-1][2] += wall
                self.stack[-1][3] += cpu
            for stages in [self.stages] + ([self.current_window["stages"]] if self.current_window else []):
                row = stages.setdefault(name, {
                    "calls": 0, "failed_calls": 0, "inclusive_wall_seconds": 0.0,
                    "exclusive_wall_seconds": 0.0, "inclusive_cpu_seconds": 0.0,
                    "exclusive_cpu_seconds": 0.0})
                row["calls"] += 1
                row["failed_calls"] += failed
                row["inclusive_wall_seconds"] += wall
                row["exclusive_wall_seconds"] += wall - frame[2]
                row["inclusive_cpu_seconds"] += cpu
                row["exclusive_cpu_seconds"] += cpu - frame[3]

    def report(self):
        return {"schema_version": 1, "max_windows": self.max_windows,
                "stages": self.stages, "windows": self.windows,
                "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "rss_semantics": "Linux process lifetime high-water mark; not per-stage or process-tree RSS",
                "timing_semantics": "sum global exclusive spans only; inclusive parents overlap children; windows are subsets of global stages; CPU includes all process threads"}


@contextlib.contextmanager
def profile_span(name):
    profile = _PROFILE.get()
    telemetry = _TELEMETRY.get()
    with contextlib.ExitStack() as stack:
        if profile:
            stack.enter_context(profile.span(name))
        if telemetry:
            stack.enter_context(telemetry.span(name))
        yield


def profile_count(name, count):
    profile = _PROFILE.get()
    if profile and profile.current_window is not None:
        counts = profile.current_window["counts"]
        counts[name] = counts.get(name, 0) + count


def measured(name):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            profile = _PROFILE.get()
            if profile is None and _TELEMETRY.get() is None:
                return function(*args, **kwargs)
            if name == "window" and profile is not None:
                profile.window()
            try:
                with profile_span(name):
                    return function(*args, **kwargs)
            finally:
                if name == "window" and profile is not None:
                    profile.current_window = None
        return wrapped
    return decorate


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise AlignmentError(f"{name} must be finite")
    return float(value)


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def references(text):
    result = []
    offsets = [0]
    for character in text:
        offsets.append(offsets[-1]+len(character.encode("utf-8")))
    cursor = 0
    for match in WORDS.finditer(text):
        if cursor < match.start():
            result.append(reference(text, cursor, match.start(), "format", offsets))
        result.append(reference(text, match.start(), match.end(), "lexical", offsets))
        cursor = match.end()
    if cursor < len(text):
        result.append(reference(text, cursor, len(text), "format", offsets))
    return result


def reference(text, start, end, kind, offsets):
    return {"kind": kind, "text": text[start:end], "char_range": [start, end],
            "byte_range": [offsets[start], offsets[end]]}


def lexical(text):
    return [r for r in references(text) if r["kind"] == "lexical"]


@measured("lcs")
def forced_lcs(a, b, max_cells=1_000_000):
    """Return matches forced in every optimal LCS, without choosing one path."""
    n, m = len(a), len(b)
    if (n + 1) * (m + 1) > max_cells:
        raise AlignmentError("all-optimal LCS exceeds configured cell budget; text was not truncated")
    suffix = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        current, following = suffix[i], suffix[i+1]
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                current[j] = 1 + following[j+1]
            else:
                below, right = following[j], current[j+1]
                current[j] = below if below >= right else right
    ranks = {}
    possible = set()
    prefix = [0] * (m + 1)
    optimum = suffix[0][0]
    for i in range(n):
        current = [0] * (m + 1)
        following = suffix[i+1]
        for j in range(m):
            if a[i] == b[j]:
                rank = prefix[j] + 1
                current[j+1] = rank
                if rank + following[j+1] == optimum:
                    ranks.setdefault(rank, []).append((i, j))
                    possible.add(i)
            else:
                above, left = prefix[j+1], current[j]
                current[j+1] = above if above >= left else left
        prefix = current
    return {pairs[0][0]: pairs[0][1] for pairs in ranks.values() if len(pairs) == 1}, possible


def interval(value, duration, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise AlignmentError(f"{name} must contain two bounds")
    start, end = [number(v, name) for v in value]
    if not 0 <= start < end <= duration:
        raise AlignmentError(f"{name} outside audio window or unordered")
    return [start, end]


def speech_intersections(bounds, speech):
    return [{"start": max(bounds[0], r["start"]), "end": min(bounds[1], r["end"])}
            for r in speech if max(bounds[0], r["start"]) < min(bounds[1], r["end"])]


def merge_regions(regions):
    result = []
    for region in sorted(regions, key=lambda r: (r["start"], r["end"])):
        if result and region["start"] <= result[-1]["end"]:
            result[-1]["end"] = max(result[-1]["end"], region["end"])
        else:
            result.append(dict(region))
    return result


XLSR_SCORE_BOUNDARY = -8.30246553365141


@measured("xlsr_gate")
def xlsr_gate(units, evidence, greedy, speech, duration, max_cells):
    if len(evidence) != len(units):
        raise AlignmentError("XLSR omitted canonical units")
    pairs, _ = forced_lcs([u["text"].casefold() for u in units],
                          [w["text"].casefold() for w in greedy], max_cells)
    proposals, rejections = [], []
    def validate_characters(characters):
        previous = -1
        for character in characters:
            frames = character["frames"]
            if (len(frames) != 2 or any(type(v) is not int for v in frames)
                    or not 0 <= frames[0] < frames[1] or frames[0] < previous):
                raise AlignmentError("XLSR character frames invalid or unordered")
            expected = [frames[0]*320/16000, ((frames[1]-1)*320+400)/16000]
            if interval(character["support"], duration, "XLSR character") != expected:
                raise AlignmentError("XLSR character geometry mismatch")
            previous = frames[1]

    previous = -1
    for word in greedy:
        characters = word["characters"]
        if not characters or "".join(c["character"] for c in characters) != word["text"]:
            raise AlignmentError("XLSR greedy word/character identity mismatch")
        validate_characters(characters)
        for character in characters:
            lo, hi = character["frames"]
            if lo < previous:
                raise AlignmentError("XLSR greedy characters unordered")
            previous = hi
    for i, (unit, row) in enumerate(zip(units, evidence, strict=True)):
        if row["unit_byte_range"] != unit["byte_range"] or row["source_unit_text"] != unit["text"]:
            raise AlignmentError("XLSR changed canonical references")
        errors = []
        candidate = None
        if not row.get("characters"):
            errors.append(row["reason"])
        else:
            characters = row["characters"]
            if "".join(c["character"] for c in characters) != unit["text"].casefold():
                raise AlignmentError("XLSR forced character identity mismatch")
            validate_characters(characters)
            score = number(row["score"], "XLSR score")
            if score > 0:
                raise AlignmentError("XLSR log score must be nonpositive")
            if score <= XLSR_SCORE_BOUNDARY:
                errors.append("below_frozen_xlsr_score_boundary")
            if i not in pairs:
                errors.append("no_all_optimal_whole_greedy_word_identity")
            else:
                observed = greedy[pairs[i]]
                if not observed.get("left_delimiter") or not observed.get("right_delimiter"):
                    errors.append("xlsr_missing_both_delimiters")
                if len(characters) != len(observed["characters"]) or any(
                    a["character"] != b["character"]
                    or max(a["frames"][0], b["frames"][0]) >= min(a["frames"][1], b["frames"][1])
                    for a, b in zip(characters, observed["characters"])
                ):
                    errors.append("forced_greedy_character_frame_disagreement")
                if not errors:
                    supports = [c["support"] for c in characters + observed["characters"]]
                    left = interval(observed["left_delimiter"], duration, "XLSR left delimiter")
                    right = interval(observed["right_delimiter"], duration, "XLSR right delimiter")
                    if (left[0] > observed["characters"][0]["support"][0]
                            or right[1] < observed["characters"][-1]["support"][1]
                            or left[1] > right[0]):
                        raise AlignmentError("XLSR delimiters do not bracket the observed word")
                    left_end = round((left[1] - 0.025) / 0.02 + 1)
                    right_start = round(right[0] / 0.02)
                    for delimiter in (left, right):
                        first = round(delimiter[0] / 0.02)
                        last = round((delimiter[1] - 0.025) / 0.02 + 1)
                        if (first < 0 or last <= first
                                or delimiter != [first*320/16000, ((last-1)*320+400)/16000]):
                            raise AlignmentError("XLSR delimiter geometry mismatch")
                    if any(c["frames"][0] < left_end or c["frames"][1] > right_start
                           for c in characters + observed["characters"]):
                        errors.append("xlsr_character_overlaps_delimiter_frame")
                    if errors:
                        proposals.append(None)
                        rejections.append(errors)
                        continue
                    supports.extend((left, right))
                    envelope = [min(s[0] for s in supports), max(s[1] for s in supports)]
                    regions = speech_intersections(envelope, speech)
                    if not regions:
                        errors.append("no_independent_speech_support")
                    else:
                        candidate = {
                            "algorithm": "xlsr_delimited_greedy_ctc_vad",
                            "speech_support_regions": regions,
                            "uncertainty_envelope": envelope,
                            "quality": {
                                "presenceUnverified": True, "fullWordPresence": False,
                                "phonetic_identity": "delimiter_supported_presence_unverified",
                                "mean_log_character_score": score,
                                "forced_character_support": [c["support"] for c in characters],
                                "greedy_character_support": [c["support"] for c in observed["characters"]],
                                "left_delimiter": observed["left_delimiter"],
                                "right_delimiter": observed["right_delimiter"],
                            },
                        }
        proposals.append(candidate)
        rejections.append(errors)
    return proposals, rejections


@measured("tdt_mapping")
def tdt_words(metadata, text, audio_hash, duration):
    if (not isinstance(metadata, dict) or not isinstance(metadata.get("audio"), dict)
            or not isinstance(metadata.get("coordinates"), dict)):
        raise AlignmentError("invalid TDT object/audio/coordinates")
    if (type(metadata.get("schema_version")) is not int or metadata.get("schema_version") != 1 or metadata.get("kind") != "tdt_token_emission_anchors"
            or metadata.get("source_text_sha256") != text_hash(text)
            or metadata.get("audio", {}).get("sha256") != audio_hash
            or metadata["audio"].get("sample_rate") != 16000
            or number(metadata["audio"].get("duration_seconds"), "TDT duration") != duration):
        raise AlignmentError("TDT schema, source or audio identity mismatch")
    coordinates = metadata.get("coordinates", {})
    if (coordinates.get("unit") != "seconds" or coordinates.get("origin") != "input_wav_start"
            or number(coordinates.get("window_start"), "TDT window start") != 0
            or number(coordinates.get("window_end"), "TDT window end") != duration):
        raise AlignmentError("TDT coordinates differ from input WAV")
    tokens = metadata.get("tokens")
    if not isinstance(tokens, list):
        raise AlignmentError("TDT tokens must be an array")
    mapping = metadata.get("token_text_mapping", {})
    if (not isinstance(mapping, dict) or mapping.get("status") not in ("exact", "unsupported")
            or mapping.get("range_unit") != "utf8_bytes" or (text and not tokens)):
        raise AlignmentError("TDT token mapping schema or anchor coverage invalid")
    pieces = []
    encoded = text.encode("utf-8")
    cursor, previous = 0, -1
    for token in tokens:
        if not isinstance(token, dict) or not isinstance(token.get("token"), str):
            raise AlignmentError("invalid TDT token")
        point = number(token.get("emission_seconds"), "TDT anchor")
        if not previous <= point <= duration or point < 0:
            raise AlignmentError("TDT anchor outside window or unordered")
        raw = token["token"]
        claimed = token.get("text_byte_range")
        if claimed is not None:
            if (not isinstance(claimed, list) or len(claimed) != 2
                    or any(type(v) is not int for v in claimed)
                    or not 0 <= claimed[0] <= claimed[1] <= len(encoded)):
                raise AlignmentError("invalid TDT byte reference")
            try:
                decoded = encoded[claimed[0]:claimed[1]].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise AlignmentError("TDT byte reference splits UTF8") from exc
            if decoded != raw:
                raise AlignmentError("TDT byte reference does not match token")
        pieces.append((cursor, cursor+len(raw), point))
        cursor += len(raw)
        previous = point
    joined = "".join(t["token"] for t in tokens)
    if mapping["status"] == "exact":
        cursor = 0
        for token in tokens:
            end = cursor+len(token["token"].encode())
            if token.get("text_byte_range") != [cursor, end]:
                raise AlignmentError("exact TDT mapping is incomplete or unordered")
            cursor = end
        if joined != text:
            raise AlignmentError("claimed exact TDT text differs from canonical source")
    if joined != text and joined.lstrip() != text:
        return [], "tdt_text_mapping_unsupported_mms_only"
    return [{"text": r["text"].casefold(),
             "anchors": [point for lo, hi, point in pieces
                         if lo < r["char_range"][1] and hi > r["char_range"][0]]}
            for r in lexical(joined)], None


@measured("mms_gate")
def gate(units, evidence, greedy, tdt, speech, duration, threshold, max_cells):
    if len(evidence) != len(units):
        raise AlignmentError("MMS backend omitted or invented lexical units")
    characters, owners = [], []
    previous = -1
    for i, row in enumerate(evidence):
        frames = row.get("frames", [])
        spelling = row.get("romanized", "")
        scores = row.get("scores", [])
        if len(frames) != len(spelling) or len(scores) != len(frames):
            if frames or scores:
                raise AlignmentError("MMS character accounting mismatch")
            continue
        for c, bounds, score in zip(spelling, frames, scores):
            if (len(bounds) != 2 or any(type(v) is not int for v in bounds)
                    or not 0 <= bounds[0] < bounds[1] or bounds[0] < previous
                    or not 0 <= number(score, "CTC score") <= 1):
                raise AlignmentError("invalid MMS character evidence")
            previous = bounds[1]
            characters.append(c)
            owners.append((i, bounds))
        if frames:
            interval(row.get("support"), duration, "MMS support")
    pairs, _ = forced_lcs(characters, [r["character"] for r in greedy], max_cells)
    matched = {}
    for source, target in pairs.items():
        owner, bounds = owners[source]
        observed = greedy[target]["frames"]
        if max(bounds[0], observed[0]) < min(bounds[1], observed[1]):
            matched.setdefault(owner, []).append(target)
    tdt_pairs, _ = forced_lcs([u["text"].casefold() for u in units],
                             [u["text"] for u in tdt], max_cells)
    used = {target for owner in matched.values() for target in owner}
    proposals, reasons = [], []
    for i, row in enumerate(evidence):
        points = tdt[tdt_pairs[i]]["anchors"] if i in tdt_pairs else []
        support = row.get("support")
        scores = row.get("scores", [])
        score = sum(math.log(s) for s in scores)/len(scores) if scores and all(s > 0 for s in scores) else None
        found = matched.get(i, [])
        complete = bool(found) and len(found) == len(row.get("romanized", ""))
        contiguous = complete and found == list(range(found[0], found[-1]+1))
        extra_neighbors = complete and (
            (found[0] > 0 and found[0]-1 not in used)
            or (found[-1]+1 < len(greedy) and found[-1]+1 not in used))
        greedy_ok = complete and contiguous and not extra_neighbors
        temporal = bool(support) and any(support[0] <= p <= support[1] for p in points)
        accepted = score is not None and score > threshold and (greedy_ok or temporal)
        regions = speech_intersections(support, speech) if support else []
        errors = []
        if not support:
            errors.append(row.get("reason", "no_ctc_support"))
        if score is None or score <= threshold:
            errors.append("below_frozen_ctc_absence_boundary")
        if not (greedy_ok or temporal):
            errors.append("no_forced_complete_identity_or_tdt_temporal_match")
        if extra_neighbors:
            errors.append("boundaryless_ctc_partial_or_extra_neighbors")
        if not regions:
            errors.append("no_independent_speech_support")
        candidate = None
        if accepted and regions:
            candidate = {
                "algorithm": "mms_ctc_greedy_vad" if greedy_ok else "mms_ctc_tdt_vad",
                "speech_support_regions": regions,
                "uncertainty_envelope": [min([support[0], *points]), max([support[1], *points])],
                "quality": {"presenceUnverified": True, "fullWordPresence": False,
                            "phonetic_identity": "word_boundary_unverified",
                            "mean_log_character_score": score,
                            "tdt_forced_anchors": points,
                            "all_optimal_greedy_characters": len(found)}
            }
        proposals.append(candidate)
        reasons.append([] if candidate else errors)
    return proposals, reasons
