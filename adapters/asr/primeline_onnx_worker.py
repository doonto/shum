#!/usr/bin/env python3
"""Offline primeLine FP32 ONNX worker using the public onnx-asr TDT decoder."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from numbers import Real
import os
import re
import sys
import wave
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO
import types

import main as common

MANIFEST = ".shum-primeline-onnx.json"
SOURCE_MANIFEST = ".shum-manifest.json"
SOURCE_REPO = "primeline/parakeet-primeline"
SOURCE_REVISION = "3f1a9bcb611dfeda53fe74fe5f1a3d5701e8023e"
SOURCE_SHA256 = "1b7f6e4f5dcffabd44464a4f8afbb0688f71ea972c960e19efce36e73494c80f"
LOCAL_ATTENTION = {"type": "rel_pos_local_attn", "context_size": [256, 256],
                   "global_tokens": 0, "geometry": "bounded_overlapping_blocks", "dynamic_time": True}
LOCAL_FRONTEND = {"type": "dw_striding", "subsampling_factor": 8, "core_feature_frames": 2048,
                  "halo_feature_frames": 8, "normalization": "whole_source_before_convolution",
                  "graph": "frontend-model.onnx", "encoder_input": "subsampled_embeddings"}
LOCAL_RUNTIME = {"adapter": "onnx-asr", "version": "0.12.0", "provider": "CPUExecutionProvider",
                 "dtype": "float32", "decoder": "tdt", "decoder_state": "unbroken_whole_source"}
LOCAL_LICENSE = {"id": "cc-by-4.0", "source_model_card": "README.md",
                 "attribution": "primeline/parakeet-primeline", "url": "https://creativecommons.org/licenses/by/4.0/"}
LAYERED_ATTENTION = {**LOCAL_ATTENTION, "geometry": "bounded_per_layer_windows"}
LAYER_GRAPHS = [f"encoder-layer-{index:02d}.onnx" for index in range(23)] + ["encoder-model.onnx"]
LOCAL_LAYERS = {"graphs": LAYER_GRAPHS, "count": 24, "hidden_size": 1024,
                "core_encoder_frames": 4096, "halo_encoder_frames": [260, 260],
                "attention_context": [256, 256], "convolution_context": [4, 4],
                "convolution_kernel": 9, "convolution_normalization": "batch_norm_eval_running_stats",
                "layer_normalization": "per_frame_channels", "previous_layer": "immutable_whole_source",
                "position_scaling": "first_layer_once", "global_tokens": 0,
                "working_memory": "bounded_core_plus_halo", "sequence_buffers": 2}
CONFIG = {
    "model_type": "nemo-conformer-tdt",
    "features_size": 128,
    "subsampling_factor": 8,
    "max_tokens_per_step": 10,
}
REQUIRED = {"encoder-model.onnx", "decoder_joint-model.onnx", "vocab.txt", "config.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def regular_file(root: Path, name: str) -> Path:
    if (not isinstance(name, str) or not name or Path(name).name != name
            or name in (".", "..")):
        raise common.AdapterError(f"unsafe artifact filename: {name!r}")
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise common.AdapterError(f"missing or symlinked artifact: {path}")
    return path


def source_checkpoint(model: str) -> Path:
    directory = Path(model)
    if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
        raise common.AdapterError("--model must be an existing absolute checkpoint directory")
    return common.find_nemo_checkpoint_file(directory)


def source_provenance(source: Path) -> dict[str, str]:
    root = source.parent
    try:
        path = regular_file(root, SOURCE_MANIFEST)
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise common.AdapterError(f"invalid source model manifest: {exc}") from exc
    files = manifest.get("files")
    if (manifest.get("repo") != SOURCE_REPO or manifest.get("revision") != SOURCE_REVISION
            or not isinstance(files, dict) or source.name not in files
            or not all(isinstance(name, str) and name and
                       all(part not in ("", ".", "..") for part in name.split("/")) and
                       "\\" not in name and not name.startswith("/")
                       and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                       for name, digest in files.items())):
        raise common.AdapterError("source model manifest has wrong repo/revision/files schema")
    actual = {}
    for current, directories, names in os.walk(root, followlinks=False):
        for name in directories + names:
            item = Path(current) / name
            if item.is_symlink():
                raise common.AdapterError(f"symlink in source model: {item}")
        for name in names:
            item = Path(current) / name
            if item.name == SOURCE_MANIFEST and item.parent == root:
                continue
            relative = item.relative_to(root).as_posix()
            actual[relative] = sha256(item)
    if actual != files:
        raise common.AdapterError("source model files do not match Rust model manifest")
    return {
        "repo": manifest["repo"],
        "revision": manifest["revision"],
        "checkpoint_sha256": actual[source.name],
        "manifest_sha256": sha256(path),
    }


def artifact_dir(source: Path, explicit: str | None) -> Path:
    if explicit is not None:
        directory = Path(explicit)
    else:
        pointer = source.parent.parent / MANIFEST
        if pointer.is_symlink() or not pointer.is_file():
            raise common.AdapterError(f"--onnx-model required unless {pointer} is present")
        try:
            value = json.loads(pointer.read_text(encoding="utf-8"))["artifact_dir"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise common.AdapterError(f"invalid model-relative ONNX pointer: {exc}") from exc
        if (not isinstance(value, str) or not value or
                any(part in (".", "..") for part in Path(value).parts)):
            raise common.AdapterError("model-relative artifact_dir must not traverse directories")
        directory = Path(value) if Path(value).is_absolute() else pointer.parent / value
    if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
        raise common.AdapterError("--onnx-model must resolve to an existing absolute artifact directory")
    return directory


def export_audit(directory: Path) -> tuple[dict[str, Any], dict[str, int]]:
    try:
        audit = json.loads(regular_file(directory, "export-check.json").read_text(encoding="utf-8"))
        config = json.loads(regular_file(directory, "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise common.AdapterError(f"invalid ONNX export audit/config: {exc}") from exc
    if config != CONFIG:
        raise common.AdapterError("ONNX export is not the measured FP32 primeLine TDT configuration")
    if audit.get("checkpoint_float_dtypes") != {"torch.float32": 701}:
        raise common.AdapterError("export source is not the audited FP32 checkpoint")
    local = audit.get("attention") is not None
    layered = audit.get("attention") == LAYERED_ATTENTION
    expected_graphs = {"encoder-model.onnx", "decoder_joint-model.onnx"}
    if local:
        expected_graphs.add("frontend-model.onnx")
        if (audit.get("attention") not in (LOCAL_ATTENTION, LAYERED_ATTENTION)
                or audit.get("frontend") != LOCAL_FRONTEND
                or audit.get("runtime") != LOCAL_RUNTIME or audit.get("license") != LOCAL_LICENSE
                or audit.get("source_sha256") != SOURCE_SHA256
                or audit.get("export_settings", {}).get("checkpoint_weights_unchanged") is not True
                or audit.get("export_settings", {}).get("opset") != 17
                or audit.get("export_settings", {}).get("dtype") != "float32"):
            raise common.AdapterError("invalid pinned local-attention export capability/settings")
    if layered:
        from primeline_local_features import FEATURES_PROFILE, FEATURE_GRAPH, SOURCE_GRAPH_SHA256
        features = audit.get("features", {})
        if (audit.get("encoder_layers") != LOCAL_LAYERS
                or features.get("profile") != FEATURES_PROFILE
                or features.get("graph") != FEATURE_GRAPH
                or features.get("source_graph_sha256") != SOURCE_GRAPH_SHA256
                or features.get("runtime_module_sha256") != sha256(Path(__file__).with_name("primeline_local_features.py"))
                or features.get("graph_sha256") != sha256(regular_file(directory, FEATURE_GRAPH))
                or audit.get("export_settings", {}).get("runtime_worker_sha256") != sha256(Path(__file__))):
            raise common.AdapterError("invalid bounded encoder/features/runtime semantics")
        expected_graphs.update(LAYER_GRAPHS)
        expected_graphs.add(FEATURE_GRAPH)
    dtypes = audit.get("onnx_initializer_dtypes")
    if (not isinstance(dtypes, dict) or set(dtypes) != expected_graphs
            or any(not isinstance(counts, dict) or not counts
                   or any(key != "FLOAT" for key in counts) for counts in dtypes.values())):
        raise common.AdapterError("ONNX graphs are not the audited FP32 export")
    inventory = audit.get("files")
    if (not isinstance(inventory, dict) or not (REQUIRED | expected_graphs) <= set(inventory)
            or any(type(size) is not int or size <= 0 for size in inventory.values())):
        raise common.AdapterError("incomplete ONNX export inventory")
    for name, size in inventory.items():
        if regular_file(directory, name).stat().st_size != size:
            raise common.AdapterError(f"ONNX export size mismatch: {name}")
    return audit, inventory


def profile_sha256(audit: dict[str, Any]) -> str:
    profile = {key: audit[key] for key in ("attention", "frontend", "runtime", "encoder_layers", "features", "export_settings")}
    return hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def create_manifest(source: Path, directory: Path) -> dict[str, Any]:
    audit, inventory = export_audit(directory)
    provenance = source_provenance(source)
    if provenance["checkpoint_sha256"] != audit.get("source_sha256"):
        raise common.AdapterError("ONNX export/source checkpoint mismatch")
    manifest = {
        "version": 3 if audit.get("encoder_layers") is not None else (2 if audit.get("attention") is not None else 1),
        "source": provenance,
        "export_audit_sha256": sha256(regular_file(directory, "export-check.json")),
        "artifact_sha256": {name: sha256(regular_file(directory, name))
                            for name in sorted(inventory)},
    }
    if manifest["version"] >= 2:
        for key in ("attention", "frontend", "runtime", "license", "export_settings"):
            manifest[key] = audit[key]
    if manifest["version"] == 3:
        for key in ("encoder_layers", "features"):
            manifest[key] = audit[key]
        manifest["profile_sha256"] = profile_sha256(audit)
    return manifest


def verify_artifacts(source: Path, directory: Path, *, require_local_attention: bool = False) -> None:
    try:
        manifest = json.loads(regular_file(directory, MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise common.AdapterError(f"missing or invalid ONNX provenance: {exc}") from exc
    audit, inventory = export_audit(directory)
    if (manifest.get("version") != (3 if audit.get("encoder_layers") is not None else (2 if audit.get("attention") is not None else 1))
            or not isinstance(manifest.get("source"), dict)
            or manifest["source"].get("checkpoint_sha256") != audit.get("source_sha256")
            or manifest.get("export_audit_sha256") != sha256(regular_file(directory, "export-check.json"))
            or not isinstance(manifest.get("artifact_sha256"), dict)
            or set(manifest["artifact_sha256"]) != set(inventory)):
        raise common.AdapterError("ONNX export manifest does not match source/audit/inventory")
    if source_provenance(source) != manifest["source"]:
        raise common.AdapterError("ONNX export/source manifest mismatch")
    for name, expected in manifest["artifact_sha256"].items():
        if not isinstance(expected, str) or sha256(regular_file(directory, name)) != expected:
            raise common.AdapterError(f"ONNX artifact hash mismatch: {name}")
    if manifest["version"] >= 2:
        keys = ("attention", "frontend", "runtime", "license", "export_settings")
        if manifest["version"] == 3:
            keys += ("encoder_layers", "features")
            if manifest.get("profile_sha256") != profile_sha256(audit):
                raise common.AdapterError("ONNX layered profile hash mismatch")
        for key in keys:
            if manifest.get(key) != audit.get(key):
                raise common.AdapterError(f"ONNX manifest/audit capability mismatch: {key}")
        if (audit.get("runtime_verification", {}).get("passed") is not True
                or audit["export_settings"].get("source_attention_use_bias") is not False
                or audit["export_settings"].get("local_projection_use_bias") is not False):
            raise common.AdapterError("local artifact lacks native-local runtime verification or source bias-free invariants")
    if manifest["version"] == 3:
        verification = audit.get("runtime_verification", {})
        native = verification.get("native_local_parity", [])
        probes = verification.get("decoded_v2_parity", [])
        coalescing = verification.get("encoder_core_coalescing")
        native_boundaries = {256, 257, 1025}
        core = LOCAL_LAYERS["core_encoder_frames"]
        if coalescing is None:
            native_boundaries.update((core - 1, core, core + 1))
        required_exact = {"features_lens", "hidden_lens", "ids", "anchors", "text", "tokens", "timestamps"}
        if (not native_boundaries <= {item.get("encoded_frames") for item in native}
                or not all(item.get("length_exact") is True for item in native)
                or len(probes) < 2 or not any(item.get("duration_seconds", 0) > 81.92 for item in probes)
                or any(set(item.get("exact", {})) != required_exact
                       or not all(value is True for value in item["exact"].values()) for item in probes)
                or not re.fullmatch(r"[0-9a-f]{64}", verification.get("reference_manifest_sha256", ""))):
            raise common.AdapterError("layered artifact lacks native boundary/full TDT regression verification")
        if coalescing is not None:
            reference_audit = json.loads(regular_file(directory, "original-export-check.json").read_text(encoding="utf-8"))
            reference_manifest = json.loads(regular_file(directory, "original-primeline-manifest.json").read_text(encoding="utf-8"))
            benchmark = json.loads(regular_file(directory, "core-coalescing-benchmark.json").read_text(encoding="utf-8"))
            decoded = coalescing.get("decoded_parity", [])
            stats = benchmark.get("statistics", {}).get(str(core), {})
            reference_hash = sha256(regular_file(directory, "original-primeline-manifest.json"))
            if (coalescing.get("passed") is not True
                    or coalescing.get("baseline_core_encoder_frames") != 1024
                    or coalescing.get("candidate_core_encoder_frames") != core
                    or reference_audit.get("encoder_layers") != {**LOCAL_LAYERS, "core_encoder_frames": 1024}
                    or coalescing.get("reference_manifest_sha256") != reference_hash
                    or benchmark.get("reference_manifest_sha256") != reference_hash
                    or coalescing.get("original_audit_sha256") != sha256(regular_file(directory, "original-export-check.json"))
                    or reference_manifest.get("export_audit_sha256") != coalescing.get("original_audit_sha256")
                    or reference_manifest.get("source") != manifest["source"]
                    or coalescing.get("reference_worker_sha256") != reference_audit.get("export_settings", {}).get("runtime_worker_sha256")
                    or benchmark.get("runtime_worker_sha256") != coalescing.get("reference_worker_sha256")
                    or benchmark.get("source_sha256") != audit["source_sha256"]
                    or coalescing.get("benchmark") != stats
                    or stats.get("gain_fraction", 0) <= 0
                    or len(stats.get("counterbalanced_cycle_gains", [])) < 2
                    or not all(gain > 0 for gain in stats["counterbalanced_cycle_gains"])
                    or not reference_manifest.get("artifact_sha256")
                    or any(manifest["artifact_sha256"].get(name) != digest
                           for name, digest in reference_manifest["artifact_sha256"].items())
                    or not {core - 1, core, core + 1} <= {item.get("encoded_frames") for item in decoded}
                    or not any(item.get("encoded_frames", 0) > core + 1 for item in decoded)
                    or any(set(item.get("exact", {})) != required_exact
                           or not all(value is True for value in item["exact"].values())
                           or item.get("companion_exact") is not True
                           or item.get("token_text_mapping", {}).get("status") != "exact" for item in decoded)):
                raise common.AdapterError("coalesced artifact lacks bound original graphs/whole-encoder timing/full TDT boundary parity")
    if require_local_attention and (manifest.get("version") != 3 or manifest.get("attention") != LAYERED_ATTENTION):
        raise common.AdapterError("--require-local-attention requires the verified bounded-memory v3 layered FP32 local relative attention [256,256] export")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, choices=("nemo",))
    parser.add_argument("--model", required=True)
    parser.add_argument("--onnx-model", help="Absolute directory of audited FP32 ONNX graphs")
    parser.add_argument("--require-local-attention", action="store_true",
                        help="Require verified v3 bounded-memory whole-source local attention [256,256]")
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--alignment-metadata", action="store_true",
                        help="Write <output>.alignment.json from the same TDT recognition pass")
    parser.add_argument("--print-manifest", action="store_true",
                        help="Print a provenance manifest for an audited export; do not load the model")
    args = parser.parse_args(argv)
    if args.print_manifest:
        if args.serve or args.input or args.output or args.alignment_metadata or not args.onnx_model:
            parser.error("--print-manifest requires --onnx-model and no clip/serve arguments")
    elif args.serve:
        if args.input or args.output:
            parser.error("--serve cannot be combined with --input/--output")
    elif not args.input or not args.output:
        parser.error("single-clip mode requires --input and --output")
    return args


def phase_marker(value: dict[str, Any]) -> None:
    """Only compute phase/counts and memory; never source paths or content."""
    import resource
    import time
    with Path("/proc/self/statm").open() as stream:
        rss = int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    fields = {key: item for key, item in value.items()
              if key in {"stage", "layer", "completed", "total", "input_frames", "core_frames", "total_frames", "feature_frames", "valid_frames"}}
    fields.update(event="primeline_compute", monotonic_seconds=time.monotonic(),
                  rss_bytes=rss, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    print(json.dumps(fields, separators=(",", ":")), file=sys.stderr, flush=True)


def bounded_layer_encode(layers: Sequence[Any], embeddings: Any, lengths: Any) -> tuple[Any, Any]:
    """Each layer reads immutable previous-layer states; only cores are retained."""
    import numpy as np
    if len(layers) != LOCAL_LAYERS["count"] or embeddings.shape[0] != 1:
        raise ValueError("layered encoder requires the 24 pinned layers and one source")
    frames = embeddings.shape[-1]
    core = LOCAL_LAYERS["core_encoder_frames"]
    left_halo, right_halo = LOCAL_LAYERS["halo_encoder_frames"]
    previous, following = embeddings, np.empty_like(embeddings)
    for index, session in enumerate(layers):
        phase_marker({"stage": "encoder_layer", "layer": index, "completed": 0, "total_frames": frames})
        for start in range(0, frames, core):
            end = min(frames, start + core)
            left, right = max(0, start - left_halo), min(frames, end + right_halo)
            window = np.ascontiguousarray(previous[:, :, left:right])
            outputs, output_lengths = session.run(["outputs", "encoded_lengths"], {
                "audio_signal": window,
                "length": np.clip(lengths - left, 0, right - left).astype(np.int64),
            })
            if outputs.shape != window.shape or not np.array_equal(output_lengths, np.clip(lengths - left, 0, right - left)):
                raise ValueError("layer graph changed time geometry")
            following[:, :, start:end] = outputs[:, :, start - left:end - left]
            phase_marker({"stage": "encoder_layer", "layer": index, "completed": end,
                          "total_frames": frames, "input_frames": right - left, "core_frames": end - start})
            del window, outputs
        previous, following = following, previous
    phase_marker({"stage": "encoder_complete", "completed": frames, "total_frames": frames})
    return previous, lengths


def bounded_frontend_encode(asr: Any, frontend: Any, features: Any, features_lens: Any,
                            layers: Sequence[Any] | None = None) -> tuple[Any, Any]:
    """Convolve already whole-source-normalized features without recentering blocks.

    Three stride-2, kernel-3 convolutions have input radius seven. An eight-frame
    halo, aligned to the total stride, reproduces interior and actual file-edge
    padding exactly. Encoder/TDT still consume one complete source sequence.
    """
    import numpy as np
    batch, _, frames = features.shape
    if batch != 1 or frames <= 0:
        raise ValueError("whole-source local frontend requires one nonempty source")
    core = LOCAL_FRONTEND["core_feature_frames"]
    halo = LOCAL_FRONTEND["halo_feature_frames"]
    stride = LOCAL_FRONTEND["subsampling_factor"]
    embeddings = None
    if layers is not None:
        phase_marker({"stage": "frontend", "completed": 0, "total_frames": frames})
    for start in range(0, frames, core):
        end = min(start + core, frames)
        left, right = max(0, start - halo), min(frames, end + halo)
        value, _ = frontend.run(["outputs", "encoded_lengths"], {
            "audio_signal": np.ascontiguousarray(features[:, :, left:right]),
            "length": np.clip(features_lens - left, 0, right - left).astype(np.int64),
        })
        first, count = (start - left) // stride, (end - start + stride - 1) // stride
        if embeddings is None:
            embeddings = np.empty((batch, value.shape[1], (frames + stride - 1) // stride), dtype=np.float32)
        embeddings[:, :, start // stride:start // stride + count] = value[:, :, first:first + count]
        if layers is not None:
            phase_marker({"stage": "frontend", "completed": end, "total_frames": frames,
                          "input_frames": right - left, "core_frames": end - start})
    lengths = (features_lens + stride - 1) // stride
    if layers is None:
        outputs, output_lengths = asr._encoder.run(["outputs", "encoded_lengths"],
                                                  {"audio_signal": embeddings, "length": lengths})
    else:
        outputs, output_lengths = bounded_layer_encode(layers, embeddings, lengths)
    return outputs.transpose(0, 2, 1), output_lengths


def load_model(directory: Path, threads: int) -> Any:
    try:
        import onnx_asr
        import onnxruntime as ort
    except ImportError as exc:
        raise common.AdapterError("Install onnx-asr and onnxruntime in an isolated CPU environment") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    audit, _ = export_audit(directory)
    local = audit.get("attention") in (LOCAL_ATTENTION, LAYERED_ATTENTION)
    layered = audit.get("attention") == LAYERED_ATTENTION
    if local:
        from importlib.metadata import version
        if version("onnx-asr") != LOCAL_RUNTIME["version"]:
            raise common.AdapterError("local frontend requires the audited onnx-asr 0.12.0 decoder/runtime API")
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    try:
        if layered:
            from onnx_asr.loader import Manager
            from primeline_local_features import BoundedNemoPreprocessor
            manager = Manager(sess_options=options, providers=["CPUExecutionProvider"])
            def create_preprocessor(manager, name):
                if name != "nemo128":
                    raise common.AdapterError("bounded feature factory supports pinned nemo128 only")
                return BoundedNemoPreprocessor(directory, sess_options=options, progress=phase_marker)
            manager._create_preprocessor = types.MethodType(create_preprocessor, manager)
            model = manager.create_asr("nemo-conformer-tdt", directory, quantization=None, offline=True).with_timestamps()
        else:
            model = onnx_asr.load_model(
                "nemo-conformer-tdt", path=directory, quantization=None,
                providers=["CPUExecutionProvider"], sess_options=options,
            ).with_timestamps()
        if (model.asr._encoder.get_providers() != ["CPUExecutionProvider"]
                or model.asr._decoder_joint.get_providers() != ["CPUExecutionProvider"]):
            raise common.AdapterError("ONNX graphs must run on CPUExecutionProvider only")
        if local:
            frontend = ort.InferenceSession(str(regular_file(directory, "frontend-model.onnx")),
                                           sess_options=options, providers=["CPUExecutionProvider"])
            if frontend.get_providers() != ["CPUExecutionProvider"]:
                raise common.AdapterError("local frontend must run on CPUExecutionProvider only")
            layers = None
            if layered:
                # encoder-model is the real weighted final layer loaded by the
                # public TDT wrapper, not an unused full encoder or identity.
                layers = [ort.InferenceSession(str(regular_file(directory, name)), sess_options=options,
                                              providers=["CPUExecutionProvider"]) for name in LAYER_GRAPHS[:-1]]
                layers.append(model.asr._encoder)
                if any(session.get_providers() != ["CPUExecutionProvider"] for session in layers):
                    raise common.AdapterError("layer graphs must run on CPUExecutionProvider only")
            model.asr._encode = types.MethodType(
                lambda asr, features, lengths: bounded_frontend_encode(asr, frontend, features, lengths, layers), model.asr)
            if layered:
                decode = model.asr._decoding
                def marked_decode(asr, *args, **kwargs):
                    phase_marker({"stage": "tdt_decode"})
                    yield from decode(*args, **kwargs)
                    phase_marker({"stage": "tdt_complete"})
                model.asr._decoding = types.MethodType(marked_decode, model.asr)
        return model
    except common.AdapterError:
        raise
    except Exception as exc:
        raise common.AdapterError(f"ONNX model load failed: {exc}") from exc


def alignment_metadata(result: Any, duration: float,
                       audio_sha256: str, model_manifest_sha256: str | None) -> dict[str, Any]:
    tokens = getattr(result, "tokens", None)
    timestamps = getattr(result, "timestamps", None)
    if (not isinstance(tokens, (list, tuple)) or not isinstance(timestamps, (list, tuple))
            or len(tokens) != len(timestamps)):
        raise ValueError("alignment metadata requires equally sized token and timestamp sequences")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("alignment metadata requires a finite positive WAV duration")
    entries = []
    previous = 0.0
    for index, (token, timestamp) in enumerate(zip(tokens, timestamps)):
        if not isinstance(token, str) or not token:
            raise ValueError(f"alignment token[{index}] must be a nonempty original subword string")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, Real)
                or not math.isfinite(timestamp) or not 0 <= timestamp <= duration
                or timestamp < previous):
            raise ValueError(f"alignment timestamp[{index}] must be finite, ordered and within the WAV")
        previous = float(timestamp)
        entries.append({"token": token, "emission_seconds": previous, "text_byte_range": None})
    original = "".join(tokens)
    exact = original == result.text
    mapping_method = "original_subword_concatenation"
    unmapped = []
    if not exact:
        pattern = re.compile(r"\A\s|\s\B|(\s)\b")
        replacements = {match.start(): " " if match.group(1) else "" for match in pattern.finditer(original)}
        normalized = "".join(replacements.get(index, character) for index, character in enumerate(original))
        if normalized == result.text:
            mapping_method = "onnx_asr_0.12.0_decoder_whitespace_normalization"
            exact = True
            offset = 0
            mapped = []
            for entry in entries:
                token = entry["token"]
                fragment = "".join(replacements.get(offset + index, character) for index, character in enumerate(token))
                offset += len(token)
                if fragment:
                    mapped.append({**entry, "token": fragment, "original_token": token})
                else:
                    unmapped.append({**entry, "reason": "decoder_deleted_whitespace_no_canonical_text"})
            entries = mapped
    if result.text and not entries:
        raise ValueError("alignment metadata has no anchors for nonempty recognized text")
    if exact:
        offset = 0
        for entry in entries:
            end = offset + len(entry["token"].encode("utf-8"))
            entry["text_byte_range"] = [offset, end]
            offset = end
    return {
        "schema_version": 1,
        "kind": "tdt_token_emission_anchors",
        "audio": {"sha256": audio_sha256, "sample_rate": 16000, "duration_seconds": duration},
        "coordinates": {"unit": "seconds", "origin": "input_wav_start",
                        "window_start": 0.0, "window_end": duration, "global_offset": None},
        "model": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION,
                  "decoder": CONFIG["model_type"], "artifact_manifest_sha256": model_manifest_sha256},
        "source_text_sha256": hashlib.sha256(result.text.encode("utf-8")).hexdigest(),
        "token_text_mapping": {
            "status": "exact" if exact else "unsupported",
            "reason": None if exact else "original_subword_concatenation_differs_from_recognized_text",
            "range_unit": "utf8_bytes",
            "method": mapping_method,
        },
        "tokens": entries,
        "unmapped_emissions": unmapped,
    }


def write_alignment_metadata(value: dict[str, Any], output: Path) -> None:
    temporary = Path(str(output) + ".partial")
    stream = temporary.open("x", encoding="utf-8")
    try:
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise


def transcribe(model: Any, input_path: str, duration: float, *,
               alignment_output: Path | None = None,
               model_manifest_sha256: str | None = None) -> dict[str, Any]:
    try:
        audio_sha256 = sha256(Path(input_path)) if alignment_output is not None else None
        result = model.recognize(Path(input_path))
        text = result.text
        if not isinstance(text, str):
            raise ValueError("decoder returned no text")
        if alignment_output is not None:
            assert audio_sha256 is not None
            if sha256(Path(input_path)) != audio_sha256:
                raise ValueError("input WAV changed during alignment metadata recognition")
            metadata = alignment_metadata(result, duration,
                                          audio_sha256, model_manifest_sha256)
            write_alignment_metadata(metadata, alignment_output)
        return common.build_result(text, None, [
            {"start": 0.0, "end": duration, "text": text}
        ] if text else [])
    except Exception as exc:
        raise common.AdapterError(f"ONNX transcription failed for {input_path!r}: {exc}") from exc


def validate_clip(path: str) -> tuple[Path, float]:
    input_path, duration = common.validate_input_wav(path)
    try:
        with wave.open(str(input_path), "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
                raise common.AdapterError("input must be uncompressed mono PCM16 WAV")
            if not wav.getnframes():
                raise common.AdapterError("input WAV is empty")
    except wave.Error as exc:
        raise common.AdapterError(f"invalid input WAV: {exc}") from exc
    return input_path, duration


def serve(model: Any, stdin: TextIO, stdout: TextIO, *,
          alignment_enabled: bool = False, model_manifest_sha256: str | None = None) -> int:
    for index, raw in enumerate(stdin):
        if not raw.strip():
            continue
        try:
            request = json.loads(raw)
            if not isinstance(request, dict) or not isinstance(request.get("input"), str):
                raise common.AdapterError("request must be a JSON object with string 'input'")
            path, duration = validate_clip(request["input"])
            alignment_output = None
            if alignment_enabled:
                if not isinstance(request.get("output"), str):
                    raise common.AdapterError("alignment metadata requires an absolute request 'output' path")
                output = common.validate_output_path(request["output"])
                alignment_output = Path(str(output) + ".alignment.json")
            with contextlib.redirect_stdout(sys.stderr):
                response = transcribe(model, str(path), duration, alignment_output=alignment_output,
                                      model_manifest_sha256=model_manifest_sha256)
        except Exception as exc:
            error = f"request[{index}]: {exc}"
            print(error, file=sys.stderr)
            stdout.write(json.dumps({"error": error}, ensure_ascii=False) + "\n")
            stdout.flush()
            return 1
        stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        stdout.flush()
    return 0


def run(argv: Sequence[str] | None = None, *,
        factory: Callable[[Path, int], Any] = load_model,
        stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    args = parse_args(argv)
    try:
        threads = common.validate_threads(args.threads)
        source = source_checkpoint(args.model)
        directory = artifact_dir(source, args.onnx_model)
        if args.print_manifest:
            if args.require_local_attention:
                verify_artifacts(source, directory, require_local_attention=True)
            (stdout or sys.stdout).write(json.dumps(create_manifest(source, directory), indent=2) + "\n")
            return 0
        common.configure_offline_environment()
        common.configure_thread_environment(threads)
        verify_artifacts(source, directory, require_local_attention=args.require_local_attention)
        model_manifest_sha256 = sha256(directory / MANIFEST) if args.alignment_metadata else None
        if not args.serve:
            path, duration = validate_clip(args.input)
            output = common.validate_output_path(args.output)
        with contextlib.redirect_stdout(sys.stderr):
            model = factory(directory, threads)
        if args.serve:
            return serve(model, stdin or sys.stdin, stdout or sys.stdout,
                         alignment_enabled=args.alignment_metadata,
                         model_manifest_sha256=model_manifest_sha256)
        with contextlib.redirect_stdout(sys.stderr):
            result = transcribe(
                model, str(path), duration,
                alignment_output=Path(str(output) + ".alignment.json") if args.alignment_metadata else None,
                model_manifest_sha256=model_manifest_sha256,
            )
        common.write_result(result, output)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.serve:
            stream = stdout or sys.stdout
            stream.write(json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n")
            stream.flush()
        return 1


if __name__ == "__main__":
    sys.exit(run())
