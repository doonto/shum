#!/usr/bin/env python3
"""Pinned, offline Nemotron V3 CPU adapter. No downloads or heavy imports."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import wave

COMMIT = "8c15060bf0a71d7ac4f089931f2de65418b37128"
REVISION = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
MODEL_FILE = "Nemotron-3-Diarization.q8_0.gguf"
MODEL_SHA = "08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def geometry(wav):
    with wave.open(str(wav)) as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
            raise ValueError("input must be 16 kHz mono PCM16 WAV")
        samples = stream.getnframes()
    if samples <= 0:
        raise ValueError("input WAV is empty")
    # Pinned GGUF: centered 512-point FFT, 160-sample hop, V3 factor 1.
    stride = 0.009999999776482582
    frames = samples // 160 + 1
    return dict(samples=samples, sample_rate=16000, fft=512, padding_samples=256,
                hop_samples=160, output_frames=frames, model_period_seconds=stride,
                duration=samples / 16000, horizon=frames * stride, json_rounding=0.0005)


def normalize(value, wav, policy):
    if not isinstance(value, dict) or set(value) != {"file", "segments"}:
        raise ValueError("unexpected native response schema")
    if value["file"] != str(wav) or not isinstance(value["segments"], list):
        raise ValueError("native response input mismatch or invalid segments")
    turns, anomalies = [], []
    for index, segment in enumerate(value["segments"]):
        if not isinstance(segment, dict) or set(segment) != {"start", "end", "speaker"}:
            raise ValueError("unexpected native segment schema")
        speaker = segment["speaker"]
        if type(speaker) is not int or not 1 <= speaker <= 8:
            raise ValueError("native speaker must be an integer in 1..8 (pinned GGUF)")
        start, end = segment["start"], segment["end"]
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end)):
            raise ValueError("non-finite or non-numeric native timestamp")
        if not (0 <= start < policy["duration"] and start < end
                and end <= policy["horizon"] + policy["json_rounding"]):
            raise ValueError("native timestamp outside verified frontend horizon")
        if end > policy["duration"]:
            anomalies.append(dict(index=index, speaker=speaker, original_end=end,
                                  normalized_end=policy["duration"],
                                  reason="pinned centered FFT frame horizon plus JSON rounding"))
            end = policy["duration"]
        turns.append(dict(start=start, end=end, speaker=f"speaker_{speaker}"))
    return dict(turns=turns, exclusive_turns=[]), anomalies


def validate_install(program, model):
    if model.is_dir():
        model = model / MODEL_FILE
    if sha256(model) != MODEL_SHA:
        raise ValueError("unsupported model: expected pinned Nemotron V3 Q8_0 SHA256")
    manifest = json.loads((program.parent.parent / "nemotron-runtime.json").read_text())
    if (not isinstance(manifest, dict)
            or manifest.get("commit") != COMMIT or manifest.get("version") != "0.1.0"
            or manifest.get("probe_model_sha256") != MODEL_SHA
            or manifest.get("probe_preset") != "v3-offline"
            or manifest.get("probe_success") is not True):
        raise ValueError("unsupported runtime: missing pinned V3 short-inference provenance")
    root = program.parent.parent.resolve()
    files = manifest.get("files")
    if not isinstance(files, dict) or not files or "bin/nemo-speech" not in files:
        raise ValueError("runtime manifest has no binary hashes")
    actual = {str(path.relative_to(root)) for path in root.rglob("*")
              if path.is_file() and path.name != "nemotron-runtime.json"}
    if actual != set(files):
        raise ValueError("runtime manifest does not cover the installed file inventory")
    for relative, expected in files.items():
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise ValueError("invalid runtime manifest file hashes")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError("runtime file integrity mismatch")
    if program.resolve() != root / "bin/nemo-speech":
        raise ValueError("native program is not the manifested binary")
    return model


def run_native(program, model, wav, raw, threads):
    command = [str(program), "diarize", str(wav), "--model", str(model),
               "--device", "cpu", "--preset", "v3-offline", "--format", "json",
               "--output", str(raw)]
    env = dict({key: value for key, value in os.environ.items()
                if not key.startswith("NEMO_SPEECH_")}, OMP_NUM_THREADS=str(threads),
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    # Keep the native process in Shum's owned process group: parent cancellation
    # can terminate the entire tree, including grandchildren.
    child = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE)
    previous = {}
    def cancel(signum, _frame):
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        raise InterruptedError(f"diarization cancelled (signal {signum})")
    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, cancel)
        _, stderr = child.communicate()
        if child.returncode:
            # Native diagnostics may contain local paths; do not echo arbitrary
            # native text (or credentials) into application logs.
            raise RuntimeError(f"native diarization exited with status {child.returncode}")
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if child.poll() is None:
            child.kill()
            child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "input", "output", "native-program"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--threads", required=True, type=int)
    parser.add_argument("--preset", choices=["v3-offline"], default="v3-offline")
    args = parser.parse_args(argv)
    if args.threads != 4:
        raise ValueError("pinned native runtime uses exactly four compute threads; --threads must be 4")
    for path in (args.model, args.input, args.output, args.native_program):
        if not path.is_absolute():
            raise ValueError("all paths must be absolute")
    if not args.output.parent.is_dir():
        raise ValueError("output parent directory does not exist")
    policy = geometry(args.input)
    model = validate_install(args.native_program, args.model)
    print("Nemotron native inference: operation counters unavailable", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix=".nemotron-", dir=args.output.parent) as temporary:
        raw = Path(temporary) / "native.json"
        run_native(args.native_program, model, args.input, raw, args.threads)
        # Preserve the unmodified response even when normalization rejects it.
        raw_sidecar = args.output.with_name(args.output.name + ".native.json")
        os.replace(raw, raw_sidecar)
        value = json.loads(raw_sidecar.read_text())
        result, anomalies = normalize(value, args.input, policy)
        audit = dict(source_commit=COMMIT, model_revision=REVISION,
                     model_sha256=MODEL_SHA, geometry=policy, endpoint_normalizations=anomalies)
        atomic_json(args.output.with_name(args.output.name + ".normalization.json"), audit)
        print(f"Nemotron endpoint normalization: {len(anomalies)}; "
              f"source_geometry={json.dumps(policy, allow_nan=False)}", file=sys.stderr, flush=True)
        atomic_json(args.output, result)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, wave.Error) as error:
        print(f"Nemotron adapter error: {error}", file=sys.stderr)
        sys.exit(1)
