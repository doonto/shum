#!/usr/bin/env python3
"""Export pinned FP32 primeLine with bounded feature/frontend/layer working memory.

Run in the existing isolated NeMo export environment. Verification/publication is
separate: staging exports never become a runnable artifact without a bound audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import types

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters" / "asr"))
import primeline_onnx_worker as worker


def bounded_attention(self, query, key, value, pad_mask, pos_emb, cache=None):
    """Exact +/-256 attention using 256-query/768-key overlapping blocks.

    Each matmul has fixed spatial dimensions, never a full-time square. Relative
    positions use the original NeMo local table (descending +256 through -256).
    """
    if cache is not None or self.global_tokens != 0:
        raise ValueError("offline local export forbids caches and global tokens")
    q, k, v = self.forward_qkv(query, key, value)
    batch, heads, time, width = q.shape
    w = 256
    padding = (w - time % w) % w
    q = F.pad(q, (0, 0, 0, padding))
    k = F.pad(k, (0, 0, w, padding + w))
    v = F.pad(v, (0, 0, w, padding + w))
    blocks = q.shape[2] // w
    indices = torch.arange(blocks, device=q.device).unsqueeze(1) * w + torch.arange(3 * w, device=q.device)
    kb = k[:, :, indices, :]
    vb = v[:, :, indices, :]
    qb = q.reshape(batch, heads, blocks, w, width)
    content = torch.matmul(qb + self.pos_bias_u[None, :, None, None, :], kb.transpose(-2, -1))
    p = self.linear_pos(pos_emb).reshape(1, 2 * w + 1, heads, width).transpose(1, 2)
    relative = torch.matmul(qb + self.pos_bias_v[None, :, None, None, :], p.unsqueeze(2).transpose(-2, -1))
    delta = torch.arange(3 * w, device=q.device)[None, :] - w - torch.arange(w, device=q.device)[:, None]
    lookup = (delta + w).clamp(0, 2 * w).expand(batch, heads, blocks, w, 3 * w)
    scores = (content + torch.gather(relative, -1, lookup)) / self.s_d_k
    # True file boundaries, pad_mask and +/-256 are independent constraints.
    mask = F.pad(pad_mask, (w, padding + w), value=True)[:, indices]
    valid = (delta >= -w) & (delta <= w)
    scores = scores.masked_fill(~valid[None, None, None, :, :] | mask[:, None, :, None, :], -float("inf"))
    query_mask = F.pad(pad_mask, (0, padding), value=True).reshape(batch, 1, blocks, w, 1)
    # Padded queries can have no valid keys; remove their NaNs before matmul.
    probabilities = torch.softmax(scores, -1).masked_fill(query_mask, 0.0)
    out = torch.matmul(probabilities, vb).reshape(batch, heads, -1, width)[:, :, :time]
    return self.linear_out(out.transpose(1, 2).reshape(batch, time, heads * width))


class Frontend(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.frontend = encoder.pre_encode

    def forward(self, audio_signal, length):
        value, encoded_length = self.frontend(audio_signal.transpose(1, 2), length)
        return value.transpose(1, 2), encoded_length


class EncoderLayer(nn.Module):
    def __init__(self, layer, pos_enc, *, first):
        super().__init__()
        self.layer = layer
        self.register_buffer("positions", pos_enc.pe[:, :513].clone())
        self.scale = pos_enc.xscale if first else None

    def forward(self, audio_signal, length):
        value = audio_signal.transpose(1, 2)
        if self.scale:
            value = value * self.scale
        mask = torch.arange(value.shape[1], device=value.device)[None, :] >= length[:, None]
        outputs = self.layer(x=value, pos_emb=self.positions, pad_mask=mask)
        return outputs.transpose(1, 2), length


def derive_layers_profile(encoder):
    """Reject norms/global operations whose context cannot be windowed exactly."""
    if len(encoder.layers) != 24 or encoder.out_proj is not None or encoder.reduction_position is not None:
        raise ValueError("unexpected encoder depth/projection/reduction")
    for layer in encoder.layers:
        conv, attn = layer.conv, layer.self_attn
        depthwise = conv.depthwise_conv
        context = [depthwise._left_padding, depthwise._right_padding]
        if (attn.att_context_size != [256, 256] or attn.global_tokens != 0
                or depthwise.kernel_size != (9,) or depthwise.dilation != (1,)
                or depthwise.stride != (1,) or context != [4, 4]
                or conv.norm_type != "batch_norm" or not isinstance(conv.batch_norm, nn.BatchNorm1d)
                or conv.batch_norm.training or not conv.batch_norm.track_running_stats
                or conv.batch_norm.running_mean is None or conv.batch_norm.running_var is None
                or layer.is_adapter_available()):
            raise ValueError("layer has unsupported attention/convolution/global normalization")
        for name in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
            if not isinstance(getattr(layer, name), nn.LayerNorm) or getattr(layer, name).normalized_shape != (1024,):
                raise ValueError("layer normalization is not per-frame channels")
        # Attention precedes convolution: their dependencies add, not max().
        if [attn.att_context_size[i] + context[i] for i in range(2)] != worker.LOCAL_LAYERS["halo_encoder_frames"]:
            raise ValueError("layer halo derivation mismatch")
    return worker.LOCAL_LAYERS


def export(module, inputs, destination):
    torch.onnx.export(module, inputs, str(destination), input_names=["audio_signal", "length"],
                      output_names=["outputs", "encoded_lengths"], opset_version=17,
                      dynamic_axes={"audio_signal": {0: "batch", 2: "time"}, "length": {0: "batch"},
                                    "outputs": {0: "batch", 2: "encoded_time"}, "encoded_lengths": {0: "batch"}},
                      dynamo=False, do_constant_folding=True, external_data=False)
    graph = onnx.load(str(destination), load_external_data=False)
    onnx.checker.check_model(str(destination))
    return dict(Counter(onnx.TensorProto.DataType.Name(x.data_type) for x in graph.graph.initializer
                        if x.data_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--legacy-export", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--feature-source-graph", required=True, type=Path)
    args = parser.parse_args()
    worker.common.configure_offline_environment()
    worker.common.configure_thread_environment(args.threads)
    torch.set_num_threads(args.threads)
    source = worker.source_checkpoint(str(args.model))
    provenance = worker.source_provenance(source)
    if provenance["checkpoint_sha256"] != worker.SOURCE_SHA256:
        raise ValueError("unexpected pinned source checkpoint")
    worker.verify_artifacts(source, args.legacy_export)
    args.staging.mkdir(parents=True, exist_ok=False)
    from nemo.collections.asr.models import ASRModel
    model = ASRModel.restore_from(str(source), map_location="cpu").eval().float()
    float_dtypes = dict(Counter(str(x.dtype) for x in model.state_dict().values() if x.is_floating_point()))
    if float_dtypes != {"torch.float32": 701}:
        raise ValueError(f"checkpoint dtype inventory changed: {float_dtypes}")
    before = {key: value for key, value in model.encoder.state_dict().items() if key != "pos_enc.pe"}
    model.change_attention_model(self_attention_model="rel_pos_local_attn", att_context_size=[256, 256])
    encoder = model.encoder.eval()
    # NeMo 3.0 conversion omits source use_bias=False and creates random biases.
    # Keep its native local implementation, but remove only these absent source
    # parameters before constructing the original-local numerical reference.
    for key in set(encoder.state_dict()) - set(before) - {"pos_enc.pe"}:
        if not key.endswith(".bias") or ".self_attn.linear_" not in key:
            raise ValueError(f"unexpected parameter introduced by local conversion: {key}")
        module_path, name = key.rsplit(".", 1)
        setattr(encoder.get_submodule(module_path), name, None)
    after = {key: value for key, value in encoder.state_dict().items() if key != "pos_enc.pe"}
    changed = [key for key, value in before.items() if key in after and not torch.equal(value, after[key])]
    if set(before) != set(after) or changed:
        raise ValueError(f"attention conversion changed checkpoint weights: names={set(before) ^ set(after)}, values={changed}")
    del before, after
    if encoder.pre_encode._subsampling != "dw_striding" or encoder.pre_encode.is_causal:
        raise ValueError("bounded frontend supports pinned noncausal dw_striding only")
    encoder.pre_encode.subsampling_conv_chunking_factor = 1
    layers_profile = derive_layers_profile(encoder)
    references = []
    with torch.inference_mode():
        core = layers_profile["core_encoder_frames"]
        reference_frames = sorted({769, 2041, 2049, 8193, (core - 1) * 8, core * 8, core * 8 + 1})
        for frames in reference_frames:
            torch.manual_seed(frames)
            features = torch.randn(1, 128, frames)
            length = torch.tensor([frames], dtype=torch.int64)
            output, output_length = encoder(audio_signal=features, length=length)
            references.append((features, length, output, output_length))
        for layer in encoder.layers:
            layer.self_attn.forward = types.MethodType(bounded_attention, layer.self_attn)
        frontend = Frontend(encoder).eval()
        wrappers = [EncoderLayer(layer, encoder.pos_enc, first=index == 0).eval()
                    for index, layer in enumerate(encoder.layers)]
        parity = []
        for index, (features, length, expected, expected_length) in enumerate(references):
            previous, actual_length = frontend(features, length)
            frames = previous.shape[-1]
            core = layers_profile["core_encoder_frames"]
            halo_left, halo_right = layers_profile["halo_encoder_frames"]
            for wrapper in wrappers:
                following = torch.empty_like(previous)
                for start in range(0, frames, core):
                    end = min(frames, start + core)
                    left, right = max(0, start - halo_left), min(frames, end + halo_right)
                    value, _ = wrapper(previous[:, :, left:right], (actual_length - left).clamp(0, right - left))
                    following[:, :, start:end] = value[:, :, start - left:end - left]
                previous = following
            delta = (previous - expected).abs()
            parity.append({"feature_frames": features.shape[-1], "encoded_frames": expected.shape[-1],
                           "max_absolute_error": delta.max().item(), "mean_absolute_error": delta.mean().item(),
                           "length_exact": torch.equal(actual_length, expected_length)})
            if not torch.equal(actual_length, expected_length) or not torch.allclose(previous, expected, atol=1e-3, rtol=1e-3):
                raise ValueError(f"local NeMo per-layer window parity failed: {parity[-1]}")
            np.savez(args.staging / f"reference-{index}.npz", features=features.numpy(), length=length.numpy(),
                     outputs=expected.numpy(), encoded_lengths=expected_length.numpy())
        embeddings, lengths = frontend(references[0][0], references[0][1])
        dtypes = {"frontend-model.onnx": export(frontend, (references[0][0], references[0][1]), args.staging / "frontend-model.onnx")}
        for index, (wrapper, name) in enumerate(zip(wrappers, worker.LAYER_GRAPHS, strict=True)):
            worker.phase_marker({"stage": "export_layer", "layer": index, "completed": index, "total": len(wrappers)})
            dtypes[name] = export(wrapper, (embeddings, lengths), args.staging / name)
    from primeline_local_feature_export import export_feature_graph
    features_profile = export_feature_graph(args.staging, args.feature_source_graph)
    from primeline_local_features import FEATURE_GRAPH
    dtypes[FEATURE_GRAPH] = features_profile["onnx_initializer_dtypes"]
    # The same pinned decoder is independent of encoder attention. Reuse its
    # audited bytes, not another export with different decoder numerics/settings.
    for name in ("decoder_joint-model.onnx", "vocab.txt", "config.json"):
        shutil.copyfile(args.legacy_export / name, args.staging / name)
    dtypes["decoder_joint-model.onnx"] = worker.export_audit(args.legacy_export)[0]["onnx_initializer_dtypes"]["decoder_joint-model.onnx"]
    import nemo
    audit = {"source_sha256": provenance["checkpoint_sha256"], "checkpoint_float_dtypes": float_dtypes,
             "onnx_initializer_dtypes": dtypes, "exporter": f"NeMo {nemo.__version__} / torch {torch.__version__}",
             "attention": worker.LAYERED_ATTENTION, "frontend": worker.LOCAL_FRONTEND,
             "encoder_layers": layers_profile, "features": features_profile,
             "runtime": worker.LOCAL_RUNTIME, "license": worker.LOCAL_LICENSE,
             "export_settings": {"opset": 17, "dtype": "float32", "dynamo": False,
                                 "export_script_sha256": worker.sha256(Path(__file__)),
                                 "runtime_worker_sha256": worker.sha256(Path(worker.__file__)),
                                 "source_attention_use_bias": False, "local_projection_use_bias": False,
                                 "decoder_source_manifest_sha256": worker.sha256(args.legacy_export / worker.MANIFEST),
                                 "checkpoint_weights_unchanged": True},
             "reference_local_nemo_parity": parity,
             "files": {p.name: p.stat().st_size for p in args.staging.iterdir() if p.suffix != ".npz"}}
    (args.staging / "export-check.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"staging": str(args.staging), "reference_local_nemo_parity": parity}, indent=2))


if __name__ == "__main__":
    main()
