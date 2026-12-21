#!/usr/bin/env python3
"""Dump single-layer reference hidden states from oMLX's DeepSeek-V4.1-Flash implementation.

Supports --layer 0 (local-only), --layer 1 (local + Engram), and --layer 2 (MLA-DSA compressor + indexer).
Loads ONLY `language_model.embed.weight` and `language_model.layers.<L>.*` (~3.5 GB peak),
using DiskEngramEmbedding for Engram tables so it never loads the 101 GiB tables into RAM.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Applications/oMLX.app/Contents/Resources")

import mlx.core as mx
import numpy as np
from transformers import PreTrainedTokenizerFast

from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.language import Block, hc_mixes, hc_pre_norm, hc_post, rope
from omlx.patches.deepseek_v41.quantization import QuantizedProjection
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.engram import NgramHash, build_compressed_token_map
from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding


def set_attr_path(root, dotted: str, value):
    parts = dotted.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p)
    setattr(obj, parts[-1], value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out-dir", default="/tmp/bf_layer0_ref")
    ap.add_argument("--tokens", default="0,1000,2000,3000")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = [int(t.strip()) for t in args.tokens.split(",") if t.strip()]
    layer_idx = args.layer

    raw_cfg = json.loads((model_dir / "config.json").read_text())
    tc = ModelConfig.from_dict(raw_cfg)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    qmods = raw_cfg.get("omlx_deepseek_v41", {}).get("quantized_modules", {})

    prefix = f"language_model.layers.{layer_idx}."
    engram_embed_keys = {
        prefix + "engram.embed.weight",
        prefix + "engram.embed.scales",
    }
    wanted = [
        k for k in wmap
        if (k == "language_model.embed.weight" or k.startswith(prefix))
        and k not in engram_embed_keys
    ]
    shards = sorted({wmap[k] for k in wanted})
    tensors = {}
    for sh in shards:
        loaded = mx.load(str(model_dir / sh))
        for k in wanted:
            if wmap[k] == sh:
                tensors[k] = loaded[k]
        del loaded
        mx.eval(list(tensors.values()))
    print(f"Loaded {len(tensors)} tensors from {len(shards)} shard(s) for embed + layer {layer_idx}")

    block = Block(tc, layer_idx)
    handled = set()
    scale_keys = [k for k in tensors if k.startswith(prefix) and k.endswith(".scales")]
    for sk in scale_keys:
        full_mod = sk[: -len(".scales")]
        rel_mod = full_mod[len(prefix):]
        w = tensors[full_mod + ".weight"]
        s = tensors[sk]
        spec = qmods.get(full_mod)
        if spec is None:
            bits = w.shape[-1] // s.shape[-1]
            mode = "mxfp4" if bits == 4 else "mxfp8"
            spec = {"bits": bits, "group_size": 32, "mode": mode, "quantize_input": True}
        set_attr_path(block, rel_mod, QuantizedProjection(w, s, **spec))
        handled.add(full_mod + ".weight")
        handled.add(sk)

    non_quant = [
        (k[len(prefix):], v)
        for k, v in tensors.items()
        if k.startswith(prefix) and k not in handled
    ]
    block.load_weights(non_quant, strict=False)

    # Wire DiskEngramEmbedding if this is an Engram layer (1 or 14)
    has_engram = hasattr(block, "engram") and block.engram is not None
    if has_engram:
        ew_key = prefix + "engram.embed.weight"
        es_key = prefix + "engram.embed.scales"
        block.engram.embed = DiskEngramEmbedding(
            model_dir / wmap[ew_key],
            ew_key,
            es_key,
            scale_path=model_dir / wmap[es_key],
        )
    mx.eval(block.parameters())

    embed = tensors["language_model.embed.weight"]
    ids = mx.array([tokens], dtype=mx.int32)
    x = embed[ids]
    h_in = mx.broadcast_to(x[:, :, None, :], (1, len(tokens), tc.hc_mult, tc.dim))
    pre_in = mx.concatenate(
        [mx.ones((1, len(tokens), 1), dtype=mx.float32),
         mx.zeros((1, len(tokens), tc.hc_mult - 1), dtype=mx.float32)],
        axis=-1,
    )
    mx.eval(h_in, pre_in)

    h_work = h_in
    if has_engram:
        tok = PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"))
        token_map, compressed_size = build_compressed_token_map(tok)
        assert compressed_size == tc.engram_compressed_vocab_size
        hasher = NgramHash(tc, token_map)
        hashes, _ = hasher(np.array([tokens], dtype=np.int64))
        engram_idx = tc.engram_layer_ids.index(layer_idx)
        h_after_engram = block.engram(h_work, hashes[:, :, engram_idx], None)
        mx.eval(h_after_engram)
        np.asarray(h_after_engram[0].astype(mx.float32), dtype=np.float32).tofile(
            out_dir / "h_after_engram.f32.bin"
        )
        h_work = h_after_engram

    ratio = tc.compress_ratios[layer_idx]
    layer_cache = DeepseekV41Cache(compress_ratio=ratio)
    shared = {}
    h_out, pre_out = block(h_work, pre_in, layer_cache, shared, 0, None)
    mx.eval(h_out, pre_out)

    h_in_np = np.asarray(h_in[0].astype(mx.float32), dtype=np.float32)
    h_out_np = np.asarray(h_out[0].astype(mx.float32), dtype=np.float32)
    pre_out_np = np.asarray(pre_out[0].astype(mx.float32), dtype=np.float32)

    (out_dir / "tokens.json").write_text(json.dumps(tokens))
    h_in_np.tofile(out_dir / "h_in.f32.bin")
    h_out_np.tofile(out_dir / "h_out.f32.bin")
    pre_out_np.tofile(out_dir / "pre_out.f32.bin")
    print(
        f"Wrote Layer-{layer_idx} (ratio={ratio}, engram={has_engram}) ref to {out_dir}: "
        f"h_out shape={h_out_np.shape} rms={float(np.sqrt(np.mean(h_out_np**2))):.6f} "
        f"max={float(np.max(np.abs(h_out_np))):.6f}"
    )


if __name__ == "__main__":
    main()
