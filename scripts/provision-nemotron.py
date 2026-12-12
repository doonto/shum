#!/usr/bin/env python3
"""Build/package pinned Nemotron CPU runtime, then prove V3 inference locally.

No weights download and no config mutation. Network source fetch requires
--allow-source-download. Existing tested builds use --source and --build-dir.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

COMMIT = "8c15060bf0a71d7ac4f089931f2de65418b37128"
MODEL_SHA = "08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1"
MODEL_REVISION = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"
MODEL_FILE = "Nemotron-3-Diarization.q8_0.gguf"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def command(args, **kwargs):
    subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def import_model(source, destination):
    if not destination.is_absolute() or destination.name != MODEL_REVISION:
        raise ValueError("model destination must be absolute and end with the pinned revision")
    if destination.exists():
        raise ValueError("model destination already exists; existing models are never overwritten")
    if digest(source) != MODEL_SHA:
        raise ValueError("local model SHA256 is not the supported V3 Q8_0 model")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nemotron-model-", dir=destination.parent) as temporary:
        package = Path(temporary) / "model"
        package.mkdir()
        shutil.copy2(source, package / MODEL_FILE)
        if digest(package / MODEL_FILE) != MODEL_SHA:
            raise ValueError("copied model SHA256 verification failed")
        manifest = dict(repo="nvidia/Nemotron-3-Diarization", revision=MODEL_REVISION,
                        files={MODEL_FILE: MODEL_SHA})
        (package / ".shum-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(package, destination)
    print(f"Imported pinned weights locally: {destination}")


def provision(args):
    if not args.destination.is_absolute() or args.destination.exists():
        raise ValueError("destination must be an absolute, new runtime directory")
    if digest(args.model) != MODEL_SHA:
        raise ValueError("model SHA256 is not the supported V3 Q8_0 model")
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nemotron-provision-",
                                     dir=args.destination.parent) as temporary:
        work = Path(temporary)
        source = args.source
        if source is None:
            if not args.allow_source_download:
                raise ValueError("source download needs explicit --allow-source-download consent")
            source = work / "source"
            command(["git", "clone", "--no-checkout",
                     "https://github.com/NVIDIA/NeMo-Speech.cpp.git", source])
            command(["git", "-C", source, "checkout", "--detach", COMMIT])
            command(["git", "-C", source, "submodule", "update", "--init", "ggml"])
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                           text=True).strip()
        if revision != COMMIT:
            raise ValueError("source commit is not the pinned tested runtime")
        if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain",
                                    "--untracked-files=no"], text=True).strip():
            raise ValueError("runtime source contains tracked modifications")
        build = args.build_dir
        if build is not None:
            expected_binary = "6e596a391a1e4807473fc91dac5fab6af2338887230396b4d74aef621e58d99f"
            if digest(build / "bin/nemo-speech") != expected_binary:
                raise ValueError("existing build binary is not the passport-tested executable")
        if build is None:
            build = work / "build"
            command(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                     "-DNEMO_SPEECH_BUILD_ASR=OFF", "-DNEMO_SPEECH_BUILD_DIAR=ON",
                     "-DNEMO_SPEECH_BUILD_TTS=OFF", "-DNEMO_SPEECH_BUILD_MIC_CAPTURE=OFF",
                     "-DNEMO_SPEECH_BUILD_TESTS=OFF", "-DGGML_NATIVE=OFF",
                     "-DGGML_CUDA=OFF", "-DGGML_METAL=OFF", "-DGGML_VULKAN=OFF",
                     "-DGGML_AVX=OFF", "-DGGML_AVX2=OFF", "-DGGML_FMA=OFF",
                     "-DGGML_F16C=OFF", "-DBUILD_SHARED_LIBS=ON"])
            command(["cmake", "--build", build, "--parallel", str(args.jobs)])
        package = work / "package"
        binary_dir = package / "bin"
        binary_dir.mkdir(parents=True)
        original = build / "bin/nemo-speech"
        shutil.copy2(original, binary_dir / "nemo-speech")
        # Bundle first-party/ggml shared objects, not host glibc/system libraries.
        for path in (build / "bin").iterdir():
            if ".so" in path.name and path.name.startswith(("libnemo", "libggml")):
                shutil.copy2(path, binary_dir / path.name, follow_symlinks=True)
        notices = package / "licenses"
        notices.mkdir()
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(source / name, notices / name)
        shutil.copy2(source / "ggml/LICENSE", notices / "ggml-LICENSE")
        # $ORIGIN deployment must not retain a dependency on a build checkout.
        linked = subprocess.check_output(["ldd", str(binary_dir / "nemo-speech")], text=True)
        if "not found" in linked:
            raise ValueError("packaged runtime has unresolved native dependencies")
        for line in linked.splitlines():
            if "=>" in line and ("libnemo" in line or "libggml" in line):
                resolved = Path(line.split("=>", 1)[1].strip().split()[0]).resolve()
                if not resolved.is_relative_to(package):
                    raise ValueError("runtime RPATH still depends on build checkout")
        version = subprocess.check_output([str(binary_dir / "nemo-speech"), "--version"],
                                          text=True).strip()
        if "0.1.0" not in version:
            raise ValueError("unexpected native version")
        probe = work / "probe.wav"
        with wave.open(str(probe), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(b"\0\0" * 16000)
        result = work / "probe.json"
        command([binary_dir / "nemo-speech", "diarize", probe, "--model", args.model,
                 "--device", "cpu", "--preset", "v3-offline", "--format", "json",
                 "--output", result], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                env=dict({key: value for key, value in os.environ.items()
                          if not key.startswith("NEMO_SPEECH_")},
                         HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4"), timeout=120)
        value = json.loads(result.read_text())
        if set(value) != {"file", "segments"} or value["file"] != str(probe):
            raise ValueError("short inference returned an unsupported native schema")
        files = {str(path.relative_to(package)): digest(path)
                 for path in sorted(package.rglob("*")) if path.is_file()}
        manifest = dict(commit=COMMIT, version="0.1.0", version_output=version, files=files,
                        probe_success=True, probe_model_sha256=MODEL_SHA,
                        probe_preset="v3-offline", probe_samples=16000,
                        source_binary_sha256=digest(original))
        (package / "nemotron-runtime.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(package, args.destination)
    print(f"Installed verified native runtime: {args.destination / 'bin/nemo-speech'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--import-model-to", type=Path,
                        help="Copy verified local GGUF into a new pinned revision directory with a Shum manifest")
    parser.add_argument("--import-model-only", action="store_true",
                        help="Only import local weights; no source fetch, build or inference")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--allow-source-download", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1 or (args.build_dir is not None and args.source is None):
        parser.error("positive jobs required; --build-dir requires --source")
    if args.import_model_only and args.import_model_to is None:
        parser.error("--import-model-only requires --import-model-to")
    if not args.import_model_only and args.destination is None:
        parser.error("--destination is required for native runtime provisioning")
    try:
        if args.import_model_to is not None:
            import_model(args.model, args.import_model_to)
            args.model = args.import_model_to / MODEL_FILE
        if args.import_model_only:
            return
        provision(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Nemotron provisioning failed: {error}\n")


if __name__ == "__main__":
    main()
