#!/usr/bin/env python3
"""Extract the pinned ONNX-asr pre-normalization log-mel graph.

This helper needs ONNX only in the export environment. The deployed feature
runtime uses NumPy and ONNX Runtime, not NeMo, Torch, or ONNX's exporter library.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.resources import as_file, files
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters" / "asr"))
from primeline_local_features import FEATURE_GRAPH, FEATURES_PROFILE, SOURCE_GRAPH_SHA256
import primeline_local_features


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_feature_graph(staging: str | Path, source_graph: str | Path | None = None) -> dict:
    """Write features-logmel.onnx and return its strict derivative metadata.

    Pass source_graph when the NeMo development environment does not contain
    ONNX-asr. It must be the exact bundled 0.12.0 nemo128.onnx, not a new export.
    """
    if source_graph is None:
        from importlib.metadata import version
        import onnx_asr.preprocessors

        if version("onnx-asr") != "0.12.0":
            raise ValueError("feature extraction requires pinned onnx-asr 0.12.0")
        resource = files(onnx_asr.preprocessors).joinpath("data", "nemo128.onnx")
        with as_file(resource) as bundled:
            return export_feature_graph(staging, bundled)
    import onnx

    source_graph = Path(source_graph)
    if sha256(source_graph) != SOURCE_GRAPH_SHA256:
        raise ValueError("feature source graph does not match pinned onnx-asr 0.12.0 nemo128.onnx")
    staging = Path(staging)
    staging.mkdir(parents=True, exist_ok=True)
    destination = staging / FEATURE_GRAPH
    if destination.exists():
        raise ValueError(f"refusing to overwrite derived feature graph: {destination}")
    # Extraction keeps the source window, filterbank, float constants, masking,
    # preemphasis, zero-padding and STFT math. Only whole-file normalization is
    # removed; the runtime performs the original global formula in bounded work
    # units after all raw cores have been gathered.
    source_model = onnx.shape_inference.infer_shapes(onnx.load(str(source_graph)))
    # ONNX 17's STFT inference does not propagate its dynamic time dimension
    # through MatMul/Log. Declare the inspected raw tensor's real shape before
    # extracting it as an output; otherwise checker rejects a shapeless output.
    raw_info = onnx.helper.make_tensor_value_info(
        "log_mel_spectrogram", onnx.TensorProto.FLOAT, ["batch_size", "T", 128])
    existing = next((value for value in source_model.graph.value_info
                     if value.name == raw_info.name), None)
    if existing is None:
        source_model.graph.value_info.append(raw_info)
    else:
        existing.CopyFrom(raw_info)
    graph = onnx.utils.Extractor(source_model).extract_model(
        ["waveforms", "waveforms_lens"], ["log_mel_spectrogram", "features_lens"])
    onnx.checker.check_model(graph)
    onnx.save(graph, str(destination))
    float_dtypes = dict(Counter(onnx.TensorProto.DataType.Name(value.data_type)
                               for value in graph.graph.initializer
                               if value.data_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
                                                      onnx.TensorProto.DOUBLE)))
    if set(float_dtypes) != {"FLOAT"}:
        raise ValueError(f"feature source floating-point inventory changed: {float_dtypes}")
    return {"profile": FEATURES_PROFILE.copy(), "graph": FEATURE_GRAPH,
            "graph_sha256": sha256(destination), "source_graph_sha256": SOURCE_GRAPH_SHA256,
            "runtime_module_sha256": sha256(Path(primeline_local_features.__file__)),
            "export_helper_sha256": sha256(Path(__file__)),
            "onnx_initializer_dtypes": float_dtypes}


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--source-graph", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_feature_graph(args.staging, args.source_graph), indent=2))


if __name__ == "__main__":
    main()
