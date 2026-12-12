import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
import wave

spec = importlib.util.spec_from_file_location(
    "nemotron_worker", Path(__file__).resolve().parents[1] / "nemotron_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
helper_spec = importlib.util.spec_from_file_location(
    "provision_nemotron", Path(__file__).resolve().parents[3] / "scripts/provision-nemotron.py")
helper = importlib.util.module_from_spec(helper_spec)
helper_spec.loader.exec_module(helper)


class NemotronTests(unittest.TestCase):
    def setUp(self):
        self.wav = Path("/audio.wav")
        self.policy = dict(duration=1.005, horizon=1.009999977, json_rounding=0.0005)

    def response(self, segments):
        return dict(file=str(self.wav), segments=segments)

    def segment(self, start=0, end=1, speaker=1):
        return dict(start=start, end=end, speaker=speaker)

    def test_empty_native_result(self):
        result, changes = worker.normalize(self.response([]), self.wav, self.policy)
        self.assertEqual(result, dict(turns=[], exclusive_turns=[]))
        self.assertEqual(changes, [])

    def test_overlap_and_ids_not_relabelled_by_order(self):
        result, _ = worker.normalize(self.response([
            self.segment(0.1, 0.9, 8), self.segment(0, 1, 1)]), self.wav, self.policy)
        self.assertEqual([turn["speaker"] for turn in result["turns"]],
                         ["speaker_8", "speaker_1"])
        self.assertEqual(result["turns"][0]["end"], 0.9)
        self.assertEqual(result["exclusive_turns"], [])

    def test_normalization_logged(self):
        result, changes = worker.normalize(self.response([self.segment(end=1.010)]),
                                            self.wav, self.policy)
        self.assertEqual(result["turns"][0]["end"], 1.005)
        self.assertEqual(changes[0]["original_end"], 1.010)
        self.assertEqual(changes[0]["normalized_end"], 1.005)
        self.assertIn("frame horizon", changes[0]["reason"])

    def test_bad_times(self):
        for start, end in [(-0.1, 1), (1.005, 1.01), (0, 1.011), (0, 0),
                           (1, 0.5), (math.nan, 1), (0, math.inf), (True, 1), ("0", 1)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                worker.normalize(self.response([self.segment(start, end)]),
                                 self.wav, self.policy)

    def test_bad_schema(self):
        for value in [{}, {"segments": []}, dict(file="/wrong.wav", segments=[]),
                      self.response(None), self.response([dict(start=0, end=1)]),
                      self.response([self.segment(speaker=True)]),
                      self.response([self.segment(speaker=0)]),
                      self.response([self.segment(speaker=9)]),
                      self.response([self.segment(speaker="1")])]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                worker.normalize(value, self.wav, self.policy)

    def test_varying_source_geometry_and_short_last_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "audio.wav"
            for samples in [1, 159, 160, 161, 16001, 28800000]:
                with wave.open(str(wav), "wb") as stream:
                    stream.setparams((1, 2, 16000, 0, "NONE", ""))
                    stream.writeframes(b"\0\0" * samples)
                policy = worker.geometry(wav)
                self.assertEqual(policy["output_frames"], samples // 160 + 1)
                self.assertAlmostEqual(policy["duration"], samples / 16000)
                end = round(policy["horizon"], 3)
                result, _ = worker.normalize(dict(file=str(wav), segments=[
                    self.segment(0, end)]), wav, policy)
                self.assertEqual(result["turns"][0]["end"], samples / 16000)

    def test_wrong_wav_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "bad.wav"
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((2, 2, 8000, 0, "NONE", ""))
                stream.writeframes(b"\0" * 32)
            with self.assertRaises(ValueError):
                worker.geometry(wav)

    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            worker.atomic_json(path, dict(turns=[], exclusive_turns=[]))
            self.assertEqual(json.loads(path.read_text())["turns"], [])
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_unsupported_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.write_bytes(b"old model")
            with self.assertRaisesRegex(ValueError, "unsupported model"):
                worker.validate_install(Path(directory) / "bin/nemo-speech", model)

    def test_old_runtime_rejected_despite_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            model = root / "model.gguf"
            model.write_bytes(b"weights")
            (root / "nemotron-runtime.json").write_text(json.dumps(
                dict(commit="old", version="0.1.0", probe_success=True)))
            with patch.object(worker, "sha256", return_value=worker.MODEL_SHA):
                with self.assertRaisesRegex(ValueError, "unsupported runtime"):
                    worker.validate_install(root / "bin/nemo-speech", model)

    def test_native_failure_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            program = Path(directory) / "native"
            program.write_text("#!/bin/sh\nexit 7\n")
            program.chmod(0o755)
            with self.assertRaisesRegex(RuntimeError, "status 7"):
                worker.run_native(program, Path("/model"), self.wav,
                                  Path(directory) / "raw.json", 4)

    def test_no_publication_on_bad_native_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav, output = root / "input.wav", root / "output.json"
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", ""))
                stream.writeframes(b"\0\0" * 16000)
            def bad_native(_program, _model, _wav, raw, _threads):
                raw.write_text(json.dumps(dict(file=str(wav), segments=[
                    self.segment(end=10)])))
            with patch.object(worker, "validate_install", return_value=root / "model"), \
                    patch.object(worker, "run_native", side_effect=bad_native):
                with self.assertRaises(ValueError):
                    worker.main(["--model", str(root / "model"), "--input", str(wav),
                                 "--output", str(output), "--threads", "4",
                                 "--native-program", str(root / "native")])
            self.assertFalse(output.exists())
            self.assertTrue(root.joinpath("output.json.native.json").is_file())
            self.assertFalse(any(path.name.startswith(".nemotron-") for path in root.iterdir()))

    def test_cancellation_terminates_owned_native_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pid_file = root / "child.pid"
            program = root / "native"
            program.write_text(
                f"#!{sys.executable}\nimport os,time\n"
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
            program.chmod(0o755)
            script = (
                "import importlib.util,pathlib\n"
                f"s=importlib.util.spec_from_file_location('worker',{str(Path(worker.__file__))!r})\n"
                "m=importlib.util.module_from_spec(s);s.loader.exec_module(m)\n"
                f"m.run_native(pathlib.Path({str(program)!r}),pathlib.Path('/model'),"
                f"pathlib.Path('/input'),pathlib.Path({str(root / 'raw.json')!r}),4)\n")
            process = subprocess.Popen([sys.executable, "-c", script],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                deadline = time.monotonic() + 5
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(pid_file.exists(), "native child failed to start")
                native_pid = int(pid_file.read_text())
                process.send_signal(signal.SIGTERM)
                _, stderr = process.communicate(timeout=10)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn(b"cancelled", stderr)
                with self.assertRaises(ProcessLookupError):
                    os.kill(native_pid, 0)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    def test_valid_runtime_manifest_and_tampered_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runtime"
            root.mkdir()
            (root / "bin").mkdir()
            program = root / "bin/nemo-speech"
            program.write_bytes(b"binary")
            library = root / "bin/libggml.so.0"
            library.write_bytes(b"library")
            model = Path(directory) / "model.gguf"
            model.write_bytes(b"model")
            manifest = dict(commit=worker.COMMIT, version="0.1.0",
                            probe_success=True, probe_model_sha256=worker.MODEL_SHA,
                            probe_preset="v3-offline",
                            files={"bin/nemo-speech": worker.sha256(program),
                                   "bin/libggml.so.0": worker.sha256(library)})
            (root / "nemotron-runtime.json").write_text(json.dumps(manifest))
            real_hash = worker.sha256
            with patch.object(worker, "sha256",
                              side_effect=lambda path: worker.MODEL_SHA if path == model else real_hash(path)):
                self.assertEqual(worker.validate_install(program, model), model)
                library.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                    worker.validate_install(program, model)


class ProvisionTests(unittest.TestCase):
    def test_offline_model_import_writes_standard_manifest_without_native_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "weights.gguf"
            source.write_bytes(b"test weights")
            destination = root / "models/diarization" / helper.MODEL_REVISION
            with patch.object(helper, "digest", return_value=helper.MODEL_SHA), \
                    patch.object(helper, "command") as command:
                helper.import_model(source, destination)
                command.assert_not_called()
            manifest = json.loads((destination / ".shum-manifest.json").read_text())
            self.assertEqual(manifest, dict(repo="nvidia/Nemotron-3-Diarization",
                                           revision=helper.MODEL_REVISION,
                                           files={helper.MODEL_FILE: helper.MODEL_SHA}))
            self.assertEqual((destination / helper.MODEL_FILE).read_bytes(), source.read_bytes())
            with self.assertRaisesRegex(ValueError, "already exists"):
                helper.import_model(source, destination)

    def test_offline_import_rejects_wrong_model_without_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "weights.gguf"
            source.write_bytes(b"wrong")
            destination = root / helper.MODEL_REVISION
            with self.assertRaisesRegex(ValueError, "SHA256"):
                helper.import_model(source, destination)
            self.assertFalse(destination.exists())

    def arguments(self, root):
        import argparse
        model = root / "model.gguf"
        model.write_bytes(b"test weights")
        return argparse.Namespace(destination=root / "installed", model=model,
                                  source=None, build_dir=None,
                                  allow_source_download=False, jobs=2)

    def test_source_download_requires_consent(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.arguments(Path(directory))
            with patch.object(helper, "digest", return_value=helper.MODEL_SHA), \
                    patch.object(helper, "command") as command:
                with self.assertRaisesRegex(ValueError, "explicit.*consent"):
                    helper.provision(args)
                command.assert_not_called()
            self.assertFalse(args.destination.exists())

    def test_package_bundles_libraries_licenses_and_probe_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.arguments(root)
            args.source, args.build_dir = root / "source", root / "build"
            args.source.mkdir()
            (args.source / "ggml").mkdir()
            for name in ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "ggml/LICENSE"]:
                (args.source / name).write_text("test license")
            (args.build_dir / "bin").mkdir(parents=True)
            (args.build_dir / "bin/nemo-speech").write_bytes(b"binary")
            (args.build_dir / "bin/libggml.so.0").write_bytes(b"library")
            real_digest = helper.digest
            def digest(path):
                if path == args.model:
                    return helper.MODEL_SHA
                if path == args.build_dir / "bin/nemo-speech":
                    return "6e596a391a1e4807473fc91dac5fab6af2338887230396b4d74aef621e58d99f"
                return real_digest(path)
            def output(command, **_kwargs):
                if command[0] == "git":
                    return helper.COMMIT if "rev-parse" in command else ""
                if command[0] == "ldd":
                    binary = Path(command[1])
                    return f"libggml.so.0 => {binary.parent / 'libggml.so.0'} (0x0)"
                return "nemo-speech 0.1.0"
            def inference(command, **_kwargs):
                Path(command[command.index("--output") + 1]).write_text(json.dumps(
                    dict(file=str(command[2]), segments=[])))
            with patch.object(helper, "digest", side_effect=digest), \
                    patch.object(helper.subprocess, "check_output", side_effect=output), \
                    patch.object(helper, "command", side_effect=inference):
                helper.provision(args)
            manifest = json.loads((args.destination / "nemotron-runtime.json").read_text())
            self.assertTrue(manifest["probe_success"])
            self.assertEqual(manifest["commit"], helper.COMMIT)
            for name in ["bin/nemo-speech", "bin/libggml.so.0", "licenses/LICENSE",
                         "licenses/NOTICE", "licenses/THIRD_PARTY_NOTICES.md",
                         "licenses/ggml-LICENSE"]:
                self.assertEqual(manifest["files"][name], real_digest(args.destination / name))

    def test_old_source_fails_before_build_or_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.arguments(root)
            args.source = root / "old-source"
            with patch.object(helper, "digest", return_value=helper.MODEL_SHA), \
                    patch.object(helper.subprocess, "check_output", return_value="old"), \
                    patch.object(helper, "command") as command:
                with self.assertRaisesRegex(ValueError, "source commit"):
                    helper.provision(args)
                command.assert_not_called()
            self.assertFalse(args.destination.exists())


if __name__ == "__main__":
    unittest.main()
