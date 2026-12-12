#!/usr/bin/env python3
"""Validate bounded FP32 stages and exact short v2 TDT probes; publish atomically.

Run in pinned onnx-asr 0.12.0. Reference collection runs in a separate process,
so the obsolete full encoder is never loaded alongside the new layer graphs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters" / "asr"))
import primeline_onnx_worker as worker


def observe_recognition(model, path):
    """Capture tensors and decoder emissions from one actual adapter recognition."""
    observed = {}
    asr = model.asr
    preprocessor, encode, decoding = asr._preprocessor, asr._encode, asr._decoding
    def capture_features(*args, **kwargs):
        value = preprocessor(*args, **kwargs)
        observed["features"], observed["features_lens"] = value
        return value
    def capture_hidden(*args, **kwargs):
        value = encode(*args, **kwargs)
        observed["hidden"], observed["hidden_lens"] = value
        return value
    def capture_decoding(*args, **kwargs):
        for ids, anchors, logprobs in decoding(*args, **kwargs):
            observed["ids"] = np.asarray(ids, dtype=np.int64)
            observed["anchors"] = np.asarray(anchors, dtype=np.int64)
            yield ids, anchors, logprobs
    asr._preprocessor, asr._encode, asr._decoding = capture_features, capture_hidden, capture_decoding
    try:
        result = model.recognize(path)
        observed["text"] = np.asarray(result.text)
        observed["tokens"] = np.asarray(result.tokens)
        observed["timestamps"] = np.asarray(result.timestamps, dtype=np.float64)
        return result, observed
    finally:
        asr._preprocessor, asr._encode, asr._decoding = preprocessor, encode, decoding


def numerical_difference(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"stage shape changed: {actual.shape} != {expected.shape}")
    delta = np.abs(actual - expected)
    return {"max_absolute_error": float(delta.max()), "mean_absolute_error": float(delta.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--reference-export", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--probe", type=Path, action="append", required=True)
    parser.add_argument("--capture-reference", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = worker.source_checkpoint(str(args.model))
    worker.common.configure_offline_environment()
    worker.common.configure_thread_environment(args.threads)
    args.evidence.mkdir(parents=True, exist_ok=True)
    if args.capture_reference:
        worker.verify_artifacts(source, args.reference_export)
        reference_audit, _ = worker.export_audit(args.reference_export)
        if reference_audit.get("attention") != worker.LOCAL_ATTENTION:
            raise ValueError("decoded reference must be the existing verified v2 local artifact")
        reference_model = worker.load_model(args.reference_export, args.threads)
        for index, input_path in enumerate(args.probe):
            path, duration = worker.validate_clip(str(input_path))
            if duration > 125:
                raise ValueError("this publication check accepts only short reference probes, not the failing long source")
            result, observed = observe_recognition(reference_model, path)
            np.savez(args.evidence / f"reference-probe-{index}.npz", **observed)
            metadata = worker.alignment_metadata(result, duration, worker.sha256(path),
                                                 worker.sha256(args.reference_export / worker.MANIFEST))
            (args.evidence / f"reference-probe-{index}.alignment.json").write_text(json.dumps(metadata, ensure_ascii=False) + "\n")
        return
    if args.destination.exists() or args.staging.parent != args.destination.parent:
        raise ValueError("destination must be absent and in staging's parent for atomic publication")
    audit, _ = worker.export_audit(args.staging)
    if audit.get("attention") != worker.LAYERED_ATTENTION:
        raise ValueError("verification requires the pinned v3 layered local export")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--capture-reference"], check=True)
    begin = time.monotonic()
    model = worker.load_model(args.staging, args.threads)
    load_seconds = time.monotonic() - begin
    parity = []
    for path in sorted(args.staging.glob("reference-*.npz")):
        with np.load(path) as reference:
            begin = time.monotonic()
            actual, lengths = model.asr._encode(reference["features"], reference["length"])
            expected = reference["outputs"].transpose(0, 2, 1)
            value = {"feature_frames": int(reference["features"].shape[-1]),
                     "encoded_frames": int(expected.shape[1]), "seconds": time.monotonic() - begin,
                     **numerical_difference(actual, expected),
                     "length_exact": bool(np.array_equal(lengths, reference["encoded_lengths"]))}
            parity.append(value)
            if not value["length_exact"] or not np.allclose(actual, expected, atol=1e-3, rtol=1e-3):
                raise ValueError(f"ONNX/native bias-free local NeMo mismatch: {value}")
    covered = {item["encoded_frames"] for item in parity}
    core = worker.LOCAL_LAYERS["core_encoder_frames"]
    if not {256, 257, 1025, core - 1, core, core + 1} <= covered:
        raise ValueError("missing attention/original/coalesced-core boundary native reference coverage")
    provisional = worker.create_manifest(source, args.staging)
    (args.staging / worker.MANIFEST).write_text(json.dumps(provisional, indent=2) + "\n")
    provisional_sha = worker.sha256(args.staging / worker.MANIFEST)
    probes = []
    for index, input_path in enumerate(args.probe):
        path, duration = worker.validate_clip(str(input_path))
        begin = time.monotonic()
        result, observed = observe_recognition(model, path)
        with np.load(args.evidence / f"reference-probe-{index}.npz") as reference:
            feature_delta = numerical_difference(observed["features"], reference["features"])
            hidden_delta = numerical_difference(observed["hidden"], reference["hidden"])
            exact = {key: bool(np.array_equal(observed[key], reference[key]))
                     for key in ("features_lens", "hidden_lens", "ids", "anchors", "text", "tokens", "timestamps")}
            if not all(exact.values()):
                raise ValueError(f"consumer-visible v2/layered drift on probe {index}: {exact}")
        metadata = worker.alignment_metadata(result, duration, worker.sha256(path), provisional_sha)
        if not result.text or metadata["token_text_mapping"]["status"] != "exact":
            raise ValueError("probe has no text/exact canonical UTF8 TDT mapping")
        output = args.evidence / f"probe-{index}.json"
        sidecar = Path(str(output) + ".alignment.json")
        worker.common.write_result({"text": result.text, "segments": [{"start": 0.0, "end": duration, "text": result.text}]}, output)
        worker.write_alignment_metadata(metadata, sidecar)
        probes.append({"input": str(path), "audio_sha256": metadata["audio"]["sha256"],
                       "duration_seconds": duration, "seconds": time.monotonic() - begin,
                       "feature_parity": feature_delta, "hidden_parity": hidden_delta, "exact": exact,
                       "text_sha256": metadata["source_text_sha256"], "emission_anchors": len(metadata["tokens"]),
                       "token_text_mapping": metadata["token_text_mapping"],
                       "output": str(output), "alignment_output": str(sidecar)})
    if len(probes) < 2 or not any(item["duration_seconds"] > 81.92 for item in probes):
        raise ValueError("publication requires multiple short decoded probes and one crossing the 1024-frame encoder core")
    verification = {"passed": True, "load_seconds": load_seconds, "native_local_parity": parity,
                    "decoded_v2_parity": probes,
                    "reference_manifest_sha256": worker.sha256(args.reference_export / worker.MANIFEST),
                    "quality_contribution": "not established by numerical/decoded regression parity",
                    "verification_script_sha256": worker.sha256(Path(__file__))}
    audit["runtime_verification"] = verification
    (args.staging / "export-check.json").write_text(json.dumps(audit, indent=2) + "\n")
    manifest = worker.create_manifest(source, args.staging)
    (args.staging / worker.MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    worker.verify_artifacts(source, args.staging, require_local_attention=True)
    (args.evidence / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    for path in args.staging.glob("reference-*.npz"):
        shutil.move(str(path), str(args.evidence / path.name))
    os.rename(args.staging, args.destination)
    print(json.dumps({"published": str(args.destination), "profile_sha256": manifest["profile_sha256"],
                      "verification": verification}, indent=2))


if __name__ == "__main__":
    main()
