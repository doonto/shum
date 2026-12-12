from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

from .core import (AlignmentError, XLSR_SCORE_BOUNDARY, interval, lexical, number,
                   measured, profile_span)


@measured("hash")
def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@measured("artifact_validation")
def artifact(resource):
    if not isinstance(resource, dict):
        raise AlignmentError("artifact must specify absolute path and SHA256")
    path = Path(resource.get("path", ""))
    expected = resource.get("sha256")
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or not isinstance(expected, str) or len(expected) != 64
            or digest(path) != expected):
        raise AlignmentError("missing, symlinked or hash-mismatched local artifact")
    return path


def memory_guard(minimum):
    path = Path("/proc/meminfo")
    if not path.is_file():
        raise AlignmentError("CPU memory guard requires /proc/meminfo")
    available = next(int(line.split()[1])*1024 for line in path.read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if available < minimum:
        raise AlignmentError("insufficient available memory for alignment")


def load_checkpoint(model, state):
    model.load_state_dict(state, strict=True, assign=True)
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise AlignmentError("checkpoint left unmaterialized model tensors")


class LocalBackend:
    progress = None

    @measured("backend_initialize")
    def __init__(self, resources, limits, progress=None):
        self.progress = progress
        for name, version in resources.get("runtime_packages", {}).items():
            if importlib.metadata.version(name) != version:
                raise AlignmentError(f"runtime package version mismatch: {name}")
        for name in ("torch", "torchaudio", "uroman", "faster-whisper", "onnxruntime"):
            if name not in resources.get("runtime_packages", {}):
                raise AlignmentError(f"runtime manifest missing package pin: {name}")
        self.resources, self.limits = resources, limits
        self.metrics = {"mms_encoder_calls": 0, "whisper_encoder_calls": 0,
                        "recognition_calls": 0}
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = str(limits["threads"])
        self._report("runtime_load")
        self.torch = __import__("torch")
        self.audio_module = __import__("torchaudio")
        with profile_span("uroman_load"):
            self.romanizer = __import__("uroman").Uroman()
        self.torch.set_num_threads(limits["threads"])
        memory_guard(limits["min_available_bytes"])
        weight = artifact(resources["mms"])
        manifest = json.loads(artifact(resources["mms"].get("manifest")).read_text())
        revision = manifest.get("revision", manifest.get("source_s3_version"))
        if (manifest.get("sha256") != resources["mms"]["sha256"]
                or manifest.get("bytes") != weight.stat().st_size
                or manifest.get("license") != resources["mms"].get("license")
                or revision != resources["mms"].get("revision")):
            raise AlignmentError("MMS resource does not match its pinned model manifest")
        if not resources["mms"].get("revision") or not resources["mms"].get("license"):
            raise AlignmentError("MMS revision/license pin missing")
        from torchaudio.pipelines._wav2vec2.utils import _get_model, _remove_aux_axes, _extend_model
        bundle = self.audio_module.pipelines.MMS_FA
        if any(not hasattr(bundle, name) for name in
               ("_model_type", "_params", "_remove_aux_axis", "_normalize_waveform", "get_aligner")):
            raise AlignmentError("installed torchaudio lacks required local MMS architecture capabilities")
        self._report("mms_load")
        with profile_span("mms_load"):
            with self.torch.device("meta"):
                model = _get_model(bundle._model_type, bundle._params)
            state = self.torch.load(weight, map_location="cpu", weights_only=True)
            _remove_aux_axes(state, bundle._remove_aux_axis)
            load_checkpoint(model, state)
            self.model = _extend_model(model, bundle._normalize_waveform, True, False).eval()
        self.vocabulary = bundle.get_dict(star=None)
        self.aligner = bundle.get_aligner()
        self.whisper = None
        self.whisper_encoded = None
        self.threshold = number(resources.get("score_boundary"), "frozen CTC score boundary")
        calibration = resources.get("calibration")
        if not isinstance(calibration, dict) or not calibration.get("provenance"):
            raise AlignmentError("frozen score boundary needs calibration provenance")
        self.language_codes = resources.get("language_codes", {})
        if (not isinstance(self.language_codes, dict) or not self.language_codes
                or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                       for k, v in self.language_codes.items())):
            raise AlignmentError("language_codes must explicitly configure nonempty language mappings")
        from faster_whisper.vad import get_assets_path
        vad = artifact(resources["vad"])
        if vad.resolve() != (Path(get_assets_path())/"silero_vad_v6.onnx").resolve():
            raise AlignmentError("configured VAD must match the pinned installed Silero asset")
        self.whisper_resource = resources.get("whisper")
        if self.whisper_resource:
            self._verify_whisper()
        self.xlsr_resource = resources.get("xlsr")
        self.xlsr_model = None
        self.xlsr_emissions = None
        self.window_count = 0
        self.range_identity = None
        self.speech_regions = []
        if self.xlsr_resource is not None:
            self._verify_xlsr()
            self.metrics["xlsr_encoder_calls"] = 0

    def _report(self, operation):
        if self.progress is not None:
            self.progress(operation)

    def _verify_xlsr(self):
        resource = self.xlsr_resource
        directory = Path(resource.get("directory", ""))
        if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
            raise AlignmentError("XLSR directory must be local and absolute")
        manifest = json.loads(artifact(resource.get("manifest")).read_text())
        files = resource.get("files")
        expected = {a["name"]: a["sha256"] for a in manifest["downloaded_files"]}
        if (files != expected or resource.get("revision") != manifest.get("revision")
                or resource.get("model_id") != manifest.get("id")
                or resource.get("license") != manifest.get("license")
                or resource.get("model_id") != "jonatasgrosman/wav2vec2-large-xlsr-53-german"
                or resource.get("revision") != "4b8a02957378d0f2da2ef74091156b032c485a89"
                or resource.get("license") != "Apache-2.0"
                or expected.get("pytorch_model.bin") != "bff6d75ab89d8ca9cd103df9beb9c10f547501cf5a34aeabea1c8d736c1b81cb"
                or not resource.get("revision") or not resource.get("license")
                or resource.get("languages") != ["de"]
                or number(resource.get("score_boundary"), "XLSR frozen boundary") != XLSR_SCORE_BOUNDARY
                or not resource.get("calibration", {}).get("provenance")):
            raise AlignmentError("XLSR manifest/capability/calibration identity mismatch")
        if not {"pytorch_model.bin", "config.json", "vocab.json", "preprocessor_config.json"} <= files.keys():
            raise AlignmentError("XLSR manifest lacks required assets")
        for name, sha in files.items():
            if Path(name).name != name:
                raise AlignmentError("unsafe XLSR filename")
            artifact({"path": str(directory/name), "sha256": sha})

    @measured("xlsr")
    def xlsr_align(self, units):
        memory_guard(self.limits["min_available_bytes"])
        torch = self.torch
        if self.xlsr_emissions is None:
            started = time.monotonic()
            if self.xlsr_model is None:
                self._report("xlsr_load")
                directory = Path(self.xlsr_resource["directory"])
                cfg = json.loads((directory/"config.json").read_text())
                self._load_xlsr(directory, cfg)
                self.metrics["xlsr_load_seconds"] = time.monotonic()-started
                self.metrics["xlsr_model_load_calls"] = 1
                self.metrics["resident_models"]["xlsr"] = True
            model = self.xlsr_model
            waveform = torch.from_numpy(self.waveform.copy())
            if self.xlsr_normalize:
                waveform = (waveform-waveform.mean())/torch.sqrt(waveform.var(unbiased=False)+1e-7)
            started = time.monotonic()
            self._report("xlsr_encoder")
            with profile_span("xlsr_encoder"), torch.inference_mode():
                logits, _ = model(waveform.unsqueeze(0))
                emissions = torch.log_softmax(logits[0], dim=-1)
            if (emissions.shape != ((len(waveform)-400)//320+1, len(self.xlsr_vocab))
                    or not torch.isfinite(emissions).all()):
                raise AlignmentError("XLSR emissions violate frame/vocabulary geometry")
            self.xlsr_emissions = emissions
            self.metrics.update(xlsr_encoder_calls=1, xlsr_encode_seconds=time.monotonic()-started)
            vocabulary = self.xlsr_vocab
            reverse = {v: k for k, v in vocabulary.items()}
            predictions = emissions.argmax(-1).tolist()
            events = []
            for frame, token in enumerate(predictions):
                if events and events[-1]["token"] == token:
                    events[-1]["end"] = frame+1
                else:
                    events.append({"token": token, "start": frame, "end": frame+1})
            self.xlsr_greedy = []
            current, left = [], None
            for event in events:
                token = event["token"]
                if token == self.xlsr_blank:
                    continue
                if token == vocabulary["|"]:
                    if current:
                        self.xlsr_greedy.append({"text": "".join(c["character"] for c in current),
                                                "characters": current, "left_delimiter": left,
                                                "right_delimiter": self._xlsr_support(event["start"], event["end"])})
                        current = []
                    left = self._xlsr_support(event["start"], event["end"])
                else:
                    current.append(self._xlsr_character(reverse[token], event["start"], event["end"]))
            if current:
                self.xlsr_greedy.append({"text": "".join(c["character"] for c in current),
                                        "characters": current, "left_delimiter": left, "right_delimiter": None})
        return self._xlsr_align_units(units)

    @measured("xlsr_load")
    def _load_xlsr(self, directory, cfg):
        from types import SimpleNamespace
        from torchaudio.models.wav2vec2.utils.import_huggingface import _get_config
        torch = self.torch
        with torch.device("meta"):
            model = self.audio_module.models.wav2vec2_model(
                **_get_config(SimpleNamespace(**cfg)), aux_num_out=cfg["vocab_size"])
        state = torch.load(directory/"pytorch_model.bin", map_location="cpu", weights_only=True)
        modules = [(model.feature_extractor, "wav2vec2.feature_extractor."),
                   (model.encoder.feature_projection, "wav2vec2.feature_projection."),
                   (model.encoder.transformer, "wav2vec2.encoder."),
                   (model.aux, "lm_head.")]
        for module, prefix in modules:
            load_checkpoint(module, {k[len(prefix):]: v for k, v in state.items()
                                     if k.startswith(prefix)})
        ignored = {k for k in state if not any(k.startswith(p) for _, p in modules)}
        if ignored - {"wav2vec2.masked_spec_embed"}:
            raise AlignmentError("XLSR has unmapped model tensors")
        vocabulary = json.loads((directory/"vocab.json").read_text())
        if sorted(vocabulary.values()) != list(range(cfg["vocab_size"])) or "|" not in vocabulary:
            raise AlignmentError("XLSR invalid vocabulary")
        self.xlsr_vocab = vocabulary
        self.xlsr_blank = cfg["pad_token_id"]
        self.xlsr_normalize = json.loads((directory/"preprocessor_config.json").read_text())["do_normalize"]
        self.xlsr_model = model.eval()

    @measured("xlsr_decode")
    def _xlsr_align_units(self, units):
        torch = self.torch
        output, targets, owners = [], [], []
        for i, unit in enumerate(units):
            spelling = unit["text"].casefold()
            output.append({"unit_byte_range": unit["byte_range"], "source_unit_text": unit["text"],
                           "characters": [], "reason": "xlsr_vocabulary_unmapped"})
            if any(c not in self.xlsr_vocab for c in spelling):
                continue
            if targets:
                targets.append(self.xlsr_vocab["|"])
                owners.append(None)
            targets.extend(self.xlsr_vocab[c] for c in spelling)
            owners.extend([i]*len(spelling))
        required = len(targets)+sum(a == b for a, b in zip(targets, targets[1:]))
        if not targets or required > self.xlsr_emissions.shape[0]:
            for row in output:
                row["reason"] = "xlsr_insufficient_ctc_frames"
            return output, self.xlsr_greedy
        self._report("xlsr_decode")
        path, scores = self.audio_module.functional.forced_align(
            self.xlsr_emissions.unsqueeze(0), torch.tensor([targets], dtype=torch.int64),
            blank=self.xlsr_blank)
        spans = self.audio_module.functional.merge_tokens(path[0], scores[0], blank=self.xlsr_blank)
        if [s.token for s in spans] != targets:
            raise AlignmentError("XLSR forced path changed target identity")
        reverse = {v: k for k, v in self.xlsr_vocab.items()}
        for owner, span in zip(owners, spans, strict=True):
            if owner is not None:
                output[owner]["characters"].append(
                    self._xlsr_character(reverse[span.token], span.start, span.end))
                output[owner].setdefault("weighted_scores", []).append(
                    (float(span.score), span.end-span.start))
        for row in output:
            if row["characters"]:
                values = row.pop("weighted_scores")
                row["score"] = sum(s*n for s, n in values)/sum(n for _, n in values)
        return output, self.xlsr_greedy

    @staticmethod
    def _xlsr_support(start, end):
        return [start*320/16000, ((end-1)*320+400)/16000]

    @classmethod
    def _xlsr_character(cls, character, start, end):
        return {"character": character, "frames": [start, end], "support": cls._xlsr_support(start, end)}

    def _verify_whisper(self):
        resource = self.whisper_resource
        directory = Path(resource.get("directory", ""))
        if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
            raise AlignmentError("Whisper directory must be local and absolute")
        files = resource.get("files", {})
        manifest = json.loads(artifact(resource.get("manifest")).read_text())
        if manifest.get("files") != files or manifest.get("revision") != resource.get("revision"):
            raise AlignmentError("Whisper resources differ from pinned model manifest")
        if "ctranslate2" not in self.resources["runtime_packages"]:
            raise AlignmentError("optional Whisper requires a CTranslate2 runtime pin")
        if not {"model.bin", "tokenizer.json", "config.json"} <= files.keys():
            raise AlignmentError("Whisper manifest lacks required model/tokenizer/config pins")
        actual = {p.name for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")}
        if actual != set(files):
            raise AlignmentError("Whisper manifest does not cover every model file")
        for name, sha in files.items():
            if Path(name).name != name:
                raise AlignmentError("unsafe Whisper asset name")
            artifact({"path": str(directory/name), "sha256": sha})
        if not resource.get("revision") or not resource.get("license"):
            raise AlignmentError("Whisper revision/license missing")
        if "encoder_artifact" in resource:
            cache = resource["encoder_artifact"]
            artifact(cache)
            if cache.get("model_files") != files or cache.get("model_revision") != resource["revision"]:
                raise AlignmentError("Whisper encoder cache model identity mismatch")
            if cache.get("feature_convention") not in ("faster_whisper_unpadded_v1", "faster_whisper_padded_3000_v1"):
                raise AlignmentError("Whisper encoder feature convention missing/unsupported")

    @measured("encode")
    def encode(self, audio, audio_hash, window, range_identity=None):
        import numpy as np
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        memory_guard(self.limits["min_available_bytes"])
        identity = (range_identity, audio_hash, tuple(window)) if range_identity is not None else None
        if identity is not None and identity == self.range_identity:
            self._reset_metrics()
            self.metrics["acoustic_window_reuse_calls"] = 1
            self._report("reuse_acoustic_window")
            return self.greedy, self.speech_regions
        self._reset_window()
        self.audio, self.audio_hash, self.window = audio, audio_hash, window
        if self.whisper_resource and window[1] > 30:
            raise AlignmentError("optional Whisper needs one <=30-second input window; split upstream or omit it")
        cache = self.whisper_resource.get("encoder_artifact") if self.whisper_resource else None
        if cache:
            if (cache.get("audio_sha256") != audio_hash or cache.get("window") != window
                    or cache.get("num_frames") != len(audio)//2//160
                    or cache.get("ctranslate2") != importlib.metadata.version("ctranslate2")):
                raise AlignmentError("Whisper cache audio/window/runtime identity mismatch")
            cache_path = artifact(cache)
            if cache_path.stat().st_size > 64*1024**2:
                raise AlignmentError("Whisper encoder artifact exceeds bounded tensor size")
            array = np.load(cache_path, allow_pickle=False, mmap_mode="r")
            if (not isinstance(array, np.ndarray) or array.ndim != 3 or array.shape[0] != 1
                    or any(v <= 0 for v in array.shape) or array.dtype != np.float32
                    or list(array.shape) != cache.get("shape") or not np.isfinite(array).all()):
                raise AlignmentError("invalid Whisper encoder tensor")
        with profile_span("audio_pcm_conversion"):
            waveform = self.torch.from_numpy(np.frombuffer(audio, dtype="<i2").astype(np.float32)/32768)
        self.waveform = waveform.numpy()
        started = time.monotonic()
        self._report("mms_encoder")
        with profile_span("mms_encoder"), self.torch.inference_mode():
            emissions, _ = self.model(waveform.unsqueeze(0))
        self.emissions = emissions[0].contiguous()
        expected = (len(waveform)-400)//320+1
        if self.emissions.shape != (expected, len(self.vocabulary)) or not self.torch.isfinite(self.emissions).all():
            raise AlignmentError("MMS emissions violate pinned frame/vocabulary geometry")
        self.metrics.update(mms_encoder_calls=1, mms_encode_seconds=time.monotonic()-started)
        reverse = {v: k for k, v in self.vocabulary.items()}
        self.greedy = []
        previous = 0
        for frame, token in enumerate(self.emissions.argmax(-1).tolist()):
            if token:
                if token != previous:
                    self.greedy.append({"character": reverse[token], "frames": [frame, frame+1]})
                else:
                    self.greedy[-1]["frames"][1] = frame+1
            previous = token
        options = self.resources.get("vad_options", {})
        if options.get("speech_pad_ms", 0) != 0:
            raise AlignmentError("VAD support must be unpadded")
        threshold = number(options.get("threshold", 0.5), "VAD threshold")
        if not 0 < threshold < 1:
            raise AlignmentError("VAD threshold must lie strictly between 0 and 1")
        self._report("vad")
        with profile_span("vad"):
            regions = get_speech_timestamps(self.waveform, VadOptions(
                min_speech_duration_ms=0, min_silence_duration_ms=100,
                speech_pad_ms=0, threshold=threshold))
        self.speech_regions = [{"start": r["start"]/16000, "end": r["end"]/16000} for r in regions]
        self.range_identity = identity
        return self.greedy, self.speech_regions

    def _reset_metrics(self, first_load=False):
        self.metrics = {"mms_encoder_calls": 0, "whisper_encoder_calls": 0, "recognition_calls": 0,
                        "mms_model_load_calls": int(first_load),
                        "whisper_model_load_calls": 0,
                        "resident_models": {"mms": True, "whisper": self.whisper is not None,
                                            "xlsr": self.xlsr_model is not None}}
        if self.xlsr_resource is not None:
            self.metrics.update(xlsr_encoder_calls=0, xlsr_model_load_calls=0)

    def _reset_window(self):
        self._reset_metrics(first_load=self.window_count == 0)
        self.range_identity = None
        self.speech_regions = []
        self.window_count += 1
        self.emissions = None
        self.xlsr_emissions = None
        self.whisper_encoded = None
        self.waveform = None
        self.greedy = []
        self.xlsr_greedy = []

    @measured("mms_decode")
    def align(self, units, language):
        memory_guard(self.limits["min_available_bytes"])
        output, supported, targets = [], [], []
        for i, unit in enumerate(units):
            code = self.language_codes.get(language)
            spelling = ("".join(self.romanizer.romanize_string(unit["text"].lower(), lcode=code).lower().split())
                        if code else "")
            row = {"romanized": spelling, "frames": [], "scores": [],
                   "unit_byte_range": unit["byte_range"], "source_unit_text": unit["text"],
                   "reason": "language_not_configured" if not code else "unsupported_or_empty_romanization"}
            if spelling and set(spelling) <= self.vocabulary.keys():
                supported.append(i)
                targets.append([self.vocabulary[c] for c in spelling])
            output.append(row)
        flattened = [v for target in targets for v in target]
        required = len(flattened)+sum(a == b for a, b in zip(flattened, flattened[1:]))
        if not flattened or required > self.emissions.shape[0]:
            for i in supported:
                output[i]["reason"] = "insufficient_ctc_frames_for_supplied_text"
            return output
        self._report("mms_decode")
        with profile_span("mms_forced_path"):
            spans = self.aligner(self.emissions, targets)
        if len(spans) != len(supported):
            raise AlignmentError("MMS aligner omitted target units")
        for i, target, word_spans in zip(supported, targets, spans, strict=True):
            if len(word_spans) != len(target) or [s.token for s in word_spans] != target:
                raise AlignmentError("MMS target-token identity mismatch")
            frames = [[s.start, s.end] for s in word_spans]
            output[i].update(frames=frames, scores=[s.score for s in word_spans],
                             support=[frames[0][0]*320/16000, ((frames[-1][1]-1)*320+400)/16000])
        return output

    @measured("whisper_dtw")
    def dtw(self, text, language):
        import numpy as np
        from faster_whisper import WhisperModel
        from faster_whisper.tokenizer import Tokenizer
        memory_guard(self.limits["min_available_bytes"])
        if self.whisper is None:
            self._report("whisper_load")
            resource = self.whisper_resource
            self.whisper = WhisperModel(resource["directory"], device="cpu",
                                        compute_type=resource.get("compute_type", "int8"),
                                        cpu_threads=self.limits["threads"], local_files_only=True)
            self.metrics["whisper_model_load_calls"] = 1
            self.metrics["resident_models"]["whisper"] = True
        if self.whisper_encoded is None:
            resource = self.whisper_resource
            cache = resource.get("encoder_artifact")
            if cache:
                if (cache.get("audio_sha256") != self.audio_hash or cache.get("window") != self.window
                        or cache.get("num_frames") != len(self.waveform)//160
                        or cache.get("ctranslate2") != importlib.metadata.version("ctranslate2")):
                    raise AlignmentError("Whisper cache audio/window/runtime identity mismatch")
                array = np.load(artifact(cache), allow_pickle=False)
                # CT2 validates its own encoder dimensions; rank, dtype and finiteness are checked here.
                if (array.ndim != 3 or array.shape[0] != 1 or array.dtype != np.float32
                        or list(array.shape) != cache.get("shape") or not np.isfinite(array).all()):
                    raise AlignmentError("invalid Whisper encoder tensor")
                import ctranslate2
                self.whisper_encoded = ctranslate2.StorageView.from_array(array)
            else:
                features = self.whisper.feature_extractor(self.waveform)
                if features.shape[-1] > self.whisper.feature_extractor.nb_max_frames:
                    raise AlignmentError("Whisper optional fallback exceeds one decoder window")
                self._report("whisper_encoder")
                self.whisper_encoded = self.whisper.encode(features)
                self.metrics["whisper_encoder_calls"] += 1
        model = self.whisper
        tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language=language)
        tokens = tokenizer.encode(" "+text)
        if len(tokens)+len(tokenizer.sot_sequence)+1 > model.max_length:
            raise AlignmentError("supplied Whisper text exceeds decoder context; text was not truncated")
        self._report("whisper_dtw")
        raw = model.find_alignment(tokenizer, [tokens], self.whisper_encoded, len(self.waveform)//160)[0]
        segments = [[{"seek": 0, "start": 0, "end": len(self.waveform)/16000, "tokens": tokens}]]
        model.add_word_timestamps(segments, tokenizer, self.whisper_encoded, len(self.waveform)//160,
                                  "\"'(", "\"'.,!?)", 0)
        if [t for w in raw for t in w["tokens"]] != tokens:
            raise AlignmentError("Whisper supplied-token retention mismatch")
        def expand(words):
            return [{**u, "start": float(w["start"]), "end": float(w["end"])}
                    for w in words for u in lexical(w["word"])]
        return expand(raw), expand(segments[0][0]["words"])
