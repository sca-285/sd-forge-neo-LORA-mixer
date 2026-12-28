"""Merge the mixer's LoRAs into one file, or resize one LoRA.

Each row's weights are baked in the way the WebUI applies them at generation:
text encoder modules get TE weight x BASE block weight, model modules get UNet
weight x their block's weight (1 for modules outside the blocks).

Methods (all keep each module's own key names, so the file loads anywhere the
inputs did):

  concat   Stack the ranks of every LoRA per module. The result is exactly the
           LoRAs used together; its rank is the sum of their ranks.
  svd      concat, then a truncated SVD to a fixed rank or to the share of each
           module's energy to keep. Done on the low-rank factors (QR, then an SVD
           of a small core), so nothing is mixed across LoRAs and it is fast.
  ties     TIES: per module, each LoRA's change keeps its largest share
           (density), one sign is elected per weight, and only what agrees is
           summed. Then an SVD back to a LoRA.
  dare     DARE: each LoRA's change drops weights at random (keeping density)
           and is rescaled, then summed (optionally with TIES's sign vote).

Unsupported module kinds (LoHa, LoKr, DoRA, Tucker LoCon) are reported, never
silently changed: concat copies a module that only one LoRA has as it is;
anything else stops with an error that names it.
"""

from __future__ import annotations

import json
import math
import os
import re
import time

from . import blocks

# ------------------------------------------------------------------ reading

_DOWN_UP = (
    (".lora_down.weight", ".lora_up.weight", "kohya"),
    (".lora_A.weight", ".lora_B.weight", "peft"),
    (".lora_A.default.weight", ".lora_B.default.weight", "peft_default"),
    (".lora.down.weight", ".lora.up.weight", "lora_dot"),
    (".down.weight", ".up.weight", "plain"),
)
_UNSUPPORTED = (".hada_w1_a", ".hada_w1_b", ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w2_a",
                ".lora_mid.weight", ".dora_scale", ".oft_blocks", ".w_norm", ".b_norm", ".set_weight")
_DENSE = (".diff", ".diff_b")


class MergeError(Exception):
    pass


def read_lora(path):
    """({module: {"down", "up", "alpha", "fmt"}}, {key: tensor} of dense diffs,
    [unsupported modules], metadata)."""
    from safetensors import safe_open
    tensors, meta = {}, {}
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    modules, dense, unsupported, used = {}, {}, set(), set()
    for k in tensors:
        for down_s, up_s, fmt in _DOWN_UP:
            if k.endswith(down_s):
                m = k[: -len(down_s)]
                up_k = m + up_s
                if up_k not in tensors:
                    continue
                alpha_k = m + ".alpha"
                modules[m] = {"down": tensors[k], "up": tensors[up_k], "fmt": fmt,
                              "alpha": float(tensors[alpha_k].float().item()) if alpha_k in tensors else None}
                used.update((k, up_k, alpha_k))
                break
    for k in tensors:
        if k in used:
            continue
        hit = next((s for s in _UNSUPPORTED if s in k), None)
        if hit:
            unsupported.add(k.split(hit)[0])
            continue
        if any(k.endswith(s) for s in _DENSE):
            dense[k] = tensors[k]
    for m in list(modules):          # DoRA / Tucker parts make a module non-linear or 3-factor
        if m in unsupported:
            del modules[m]
    return modules, dense, sorted(unsupported), meta


# ------------------------------------------------------------ module -> block

_TE_PREFIX = re.compile(r"^(lora_te\d?_|lora_te_|text_encoder(_\d)?\.|te\d?\.|text_encoders?\.|clip_[lg]\.|t5xxl\.|"
                        r"lora_clip_|text_model\.|base_model\.model\.text_|llama\.|qwen\d)", re.IGNORECASE)
_MODEL_PREFIX = re.compile(r"^(lora_unet_|lora_transformer_|lycoris_|transformer\.|unet\.|base_model\.model\.|"
                           r"model\.diffusion_model\.|diffusion_model\.)+")
_SD_LDM = re.compile(r"^(input_blocks|output_blocks)[._](\d+)[._]|^middle_block[._]")
_SD_DIFF = re.compile(r"^(down_blocks|up_blocks)[._](\d+)[._](attentions|resnets|downsamplers|upsamplers)[._](\d+)"
                      r"|^mid_block[._]")
_DIT_FILE = re.compile(r"^(single_transformer_blocks|transformer_blocks|double_blocks|single_blocks|joint_blocks|"
                       r"context_refiner|noise_refiner|refiner_blocks|layerwise_blocks|blocks|layers)[._](\d+)[._]")


def is_text_encoder(module):
    return bool(_TE_PREFIX.match(module))


def block_of_module(module, family):
    """'BASE', a block of `family` ('IN04', 'D07', ...) or None (outside the blocks)."""
    if is_text_encoder(module):
        return "BASE"
    canon = canonical(module)
    if canon.startswith("model:input_blocks_") or canon.startswith("model:output_blocks_") \
            or canon.startswith("model:middle_block"):
        name = canon[len("model:"):] + "_"
    else:
        name = _MODEL_PREFIX.sub("", module) + "."
    m = _SD_LDM.match(name)
    if m:
        if not m.group(1):
            return "M00"
        return f"{'IN' if m.group(1) == 'input_blocks' else 'OUT'}{int(m.group(2)):02d}"
    m = _SD_DIFF.match(name)
    if m:                            # the same numbering as blocks.block_of
        if not m.group(1):
            return "M00"
        level, kind, j = int(m.group(2)), m.group(3), int(m.group(4))
        if m.group(1) == "down_blocks":
            return f"IN{3 * (level + 1) if kind == 'downsamplers' else 3 * level + j + 1:02d}"
        return f"OUT{3 * level + 2 if kind == 'upsamplers' else 3 * level + j:02d}"
    m = _DIT_FILE.match(name)
    if m:
        container, n = m.group(1), int(m.group(2))
        names = set(blocks.full_of(family) or []) if family else set()
        if container == "single_transformer_blocks":
            prefix = "S"
        elif container == "transformer_blocks":
            prefix = "D" if any(x.startswith("D") for x in names) else "T"
        else:
            prefix = blocks._DIT_PREFIX[container]
        return f"{prefix}{n:02d}"
    return None


# ------------------------------------------------------- one name per weight

# Trainers name the same weight differently (kohya "lora_unet_input_blocks_4_1_...",
# diffusers / PEFT "unet.down_blocks.1.attentions.0..."). The WebUI loads either,
# but two names for one weight in one file overwrite each other, so modules are
# grouped by a canonical id and the merged module takes the first LoRA's name.
_TE_IDS = ((re.compile(r"^(lora_te1_|lora_te_|text_encoder\.|te1?\.|lora_clip_l_|clip_l\.)", re.I), "te1"),
           (re.compile(r"^(lora_te2_|text_encoder_2\.|te2\.|clip_g\.)", re.I), "te2"),
           (re.compile(r"^(lora_te3_|text_encoder_3\.|te3\.|t5xxl\.)", re.I), "te3"))
_RESNET_INNER = {"conv1": "in_layers_2", "conv2": "out_layers_3", "time_emb_proj": "emb_layers_1",
                 "conv_shortcut": "skip_connection", "norm1": "in_layers_0", "norm2": "out_layers_0"}
_SD_TOP = {"conv_in": "input_blocks_0_0", "conv_out": "out_2", "conv_norm_out": "out_0",
           "time_embedding_linear_1": "time_embed_0", "time_embedding_linear_2": "time_embed_2",
           "add_embedding_linear_1": "label_emb_0_0", "add_embedding_linear_2": "label_emb_0_2"}
_FLUX_DOUBLE = {"attn_to_out_0": "img_attn_proj", "attn_to_add_out": "txt_attn_proj",
                "norm1_linear": "img_mod_lin", "norm1_context_linear": "txt_mod_lin",
                "ff_net_0_proj": "img_mlp_0", "ff_net_2": "img_mlp_2", "ff_context_net_0_proj": "txt_mlp_0",
                "ff_context_net_2": "txt_mlp_2", "ff_linear_in": "img_mlp_0", "ff_linear_out": "img_mlp_2",
                "ff_context_linear_in": "txt_mlp_0", "ff_context_linear_out": "txt_mlp_2"}
_FLUX_SINGLE = {"norm_linear": "modulation_lin", "proj_out": "linear2", "attn_to_out": "linear2",
                "attn_to_qkv_mlp_proj": "linear1"}
# (norm_out.linear is left out: the loader swaps its halves, so it is not the same weight layout.)
_FLUX_TOP = {"x_embedder": "img_in", "context_embedder": "txt_in", "proj_out": "final_layer_linear",
             "time_text_embed_timestep_embedder_linear_1": "time_in_in_layer",
             "time_text_embed_timestep_embedder_linear_2": "time_in_out_layer",
             "time_text_embed_text_embedder_linear_1": "vector_in_in_layer",
             "time_text_embed_text_embedder_linear_2": "vector_in_out_layer",
             "time_text_embed_guidance_embedder_linear_1": "guidance_in_in_layer",
             "time_text_embed_guidance_embedder_linear_2": "guidance_in_out_layer"}
_DIFF_PART = re.compile(r"^(down_blocks|up_blocks)_(\d+)_(attentions|resnets|downsamplers|upsamplers)_(\d+)_?(.*)$"
                        r"|^mid_block_(attentions|resnets)_(\d+)_?(.*)$")


def _underscored(module):
    return re.sub(r"[.]", "_", module)


def canonical(module):
    """A name that is the same for every naming of one weight (kohya, PEFT,
    diffusers layout of an SD UNet). 'te1:...', 'te2:...' or 'model:...'."""
    for rx, tag in _TE_IDS:
        m = rx.match(module)
        if m:
            rest = _underscored(module[m.end():])
            return f"{tag}:" + re.sub(r"^(transformer_)?", "", rest)
    if is_text_encoder(module):
        return "te:" + _underscored(_TE_PREFIX.sub("", module))
    name = _underscored(_MODEL_PREFIX.sub("", module))
    name = re.sub(r"^(lora_unet_|lora_transformer_|unet_|diffusion_model_)+", "", name)
    if name in _SD_TOP:
        return "model:" + _SD_TOP[name]
    m = _DIFF_PART.match(name)
    if m:
        if m.group(1):
            side, level, kind, j, inner = m.group(1), int(m.group(2)), m.group(3), int(m.group(4)), m.group(5)
            if side == "down_blocks":
                n = 3 * (level + 1) if kind == "downsamplers" else 3 * level + j + 1
                head = f"input_blocks_{n}_" + {"attentions": "1", "resnets": "0", "downsamplers": "0_op"}[kind]
            else:
                n = 3 * level + 2 if kind == "upsamplers" else 3 * level + j
                head = f"output_blocks_{n}_" + {"attentions": "1", "resnets": "0", "upsamplers": "up"}[kind]
        else:
            kind, j, inner = m.group(6), int(m.group(7)), m.group(8)
            head = "middle_block_1" if kind == "attentions" else f"middle_block_{2 * j}"
        if kind == "resnets":
            inner = _RESNET_INNER.get(inner, inner)
        if kind in ("downsamplers", "upsamplers"):
            inner = re.sub(r"^conv_?", "", inner)
        name = head + ("_" + inner if inner else "")
    # Flux / Chroma in diffusers names (ai-toolkit, PEFT) -> the model's own names.
    # q / k / v of a fused qkv stay apart: the loader keeps them as separate slices.
    m = re.match(r"^(transformer_blocks|single_transformer_blocks)_(\d+)_(.+)$", name)
    if m and m.group(3) in (_FLUX_DOUBLE if m.group(1) == "transformer_blocks" else _FLUX_SINGLE):
        table = _FLUX_DOUBLE if m.group(1) == "transformer_blocks" else _FLUX_SINGLE
        head = "double_blocks" if m.group(1) == "transformer_blocks" else "single_blocks"
        name = f"{head}_{m.group(2)}_{table[m.group(3)]}"
    elif name in _FLUX_TOP:
        name = _FLUX_TOP[name]
    # An upsampler's index in the LDM layout depends on the model; name it by block
    name = re.sub(r"^output_blocks_(\d+)_[12]_conv$", r"output_blocks_\1_up", name)
    # Old diffusers attention-processor names
    name = re.sub(r"_processor_to_out(_lora)?$", "_to_out_0", name)
    name = re.sub(r"_processor_(to_[qkv])(_lora)?$", r"_\1", name)
    name = re.sub(r"^class_embedding_linear_([12])$", lambda m: f"label_emb_0_{0 if m.group(1) == '1' else 2}", name)
    return "model:" + name


# ------------------------------------------------------------------ factors

def _flat(t):
    return t.reshape(t.shape[0], -1)


def _scaled_factors(mod, strength):
    """(up 2-D, down 2-D) with alpha / rank and strength in the down factor."""
    down, up = mod["down"].float(), mod["up"].float()
    rank = down.shape[0]
    scale = (mod["alpha"] / rank) if mod["alpha"] is not None else 1.0
    return _flat(up), _flat(down) * (scale * strength)


def _reshape(up2, down2, ref):
    """Give 2-D factors the layout of the module they came from (conv kernels)."""
    down_ref, up_ref = ref["down"], ref["up"]
    r = down2.shape[0]
    down = down2.reshape((r,) + tuple(down_ref.shape[1:])) if down_ref.dim() > 2 else down2
    up = up2.reshape((up2.shape[0], r) + tuple(up_ref.shape[2:])) if up_ref.dim() > 2 else up2
    return up.contiguous(), down.contiguous()


def _svd_factors(up, down, rank=None, energy=None):
    """Truncated SVD of up @ down without forming it: (up', down', kept energy)."""
    import torch
    r = down.shape[0]
    qu, ru = torch.linalg.qr(up)                 # up = qu ru
    qd, rd = torch.linalg.qr(down.T)             # down = rd^T qd^T
    core = ru @ rd.T                             # r x r
    p, s, vt = torch.linalg.svd(core)
    total = float((s ** 2).sum())
    k = r
    if energy is not None and total > 0:
        cum = torch.cumsum(s ** 2, 0) / total
        k = int((cum < energy).sum().item()) + 1
    if rank is not None:
        k = min(k, rank)
    k = max(1, min(k, s.shape[0]))
    root = s[:k].sqrt()
    new_up = (qu @ p[:, :k]) * root
    new_down = (root[:, None] * vt[:k]) @ qd.T
    kept = float((s[:k] ** 2).sum()) / total if total > 0 else 1.0
    return new_up, new_down, kept


def _svd_dense(delta, rank=None, energy=None):
    import torch
    q = min(delta.shape) if rank is None else min(min(delta.shape), max(rank, 1) + 8)
    if q >= min(delta.shape) or min(delta.shape) <= 512:
        u, s, vt = torch.linalg.svd(delta, full_matrices=False)
    else:
        u, s, v = torch.svd_lowrank(delta, q=q, niter=4)
        vt = v.T
    total_all = float((delta ** 2).sum())
    k = s.shape[0]
    if energy is not None and total_all > 0:
        cum = torch.cumsum(s ** 2, 0) / total_all
        k = int((cum < energy).sum().item()) + 1
    if rank is not None:
        k = min(k, rank)
    k = max(1, min(k, s.shape[0]))
    root = s[:k].sqrt()
    kept = float((s[:k] ** 2).sum()) / total_all if total_all > 0 else 1.0
    return u[:, :k] * root, root[:, None] * vt[:k], kept


def _ties_dense(deltas, density, sign_vote=True, average=False):
    import torch
    trimmed = []
    for d in deltas:
        if density < 1.0:
            k = max(1, int(round(d.numel() * density)))
            thr = d.abs().flatten().kthvalue(d.numel() - k + 1).values
            d = torch.where(d.abs() >= thr, d, torch.zeros_like(d))
        trimmed.append(d)
    stack = torch.stack(trimmed)
    if sign_vote:
        sign = torch.sign(stack.sum(0))
        agree = (torch.sign(stack) == sign) & (stack != 0)
        stack = stack * agree
        if average:
            return stack.sum(0) / agree.sum(0).clamp(min=1)
    elif average:
        return stack.sum(0) / (stack != 0).sum(0).clamp(min=1)
    return stack.sum(0)


def _dare_dense(deltas, density, sign_vote, average, seed):
    import torch
    g = torch.Generator(device=deltas[0].device).manual_seed(int(seed))
    dropped = []
    for d in deltas:
        if density < 1.0:
            mask = torch.rand(d.shape, generator=g, device=d.device) < density
            d = d * mask / density
        dropped.append(d)
    return _ties_dense(dropped, 1.0, sign_vote, average)


# ------------------------------------------------------------------ merging

def row_strengths(row, split):
    """(te, unet) the WebUI uses for a mixer row (tags.tag_for)."""
    if split and abs(row["te"] - row["unet"]) > 1e-9:
        return row["te"], row["unet"]
    w = row["unet"] if split else row["w"]
    return w, w


def merge(inputs, method="concat", rank=None, energy=None, density=0.9, sign_vote=True,
          average=False, seed=0, device="cpu", progress=None):
    """inputs: [{"path", "name", "te", "unet", "weights": {block: w} or None, "family"}].

    Returns (tensors, stats)."""
    import torch
    loaded = []
    problems = []
    for inp in inputs:
        modules, dense, unsupported, meta = read_lora(inp["path"])
        if unsupported:
            problems.append((inp["name"], unsupported))
        loaded.append((inp, modules, dense, meta))
    if problems and method != "concat":
        names = "; ".join(f"{n}: {len(u)} module(s), e.g. {u[0]}" for n, u in problems)
        raise MergeError(f"LoHa / LoKr / DoRA / Tucker modules cannot be merged with {method}: {names}")

    def strength(inp, module):
        block = block_of_module(module, inp.get("family"))
        base = inp["te"] if block == "BASE" else inp["unet"]
        w = inp.get("weights") or {}
        return base * (float(w.get(block, 1.0)) if block is not None else 1.0)

    by_module, first_name = {}, {}
    for idx, (inp, modules, _dense, _meta) in enumerate(loaded):
        for m, mod in modules.items():
            cid = canonical(m)
            name = first_name.setdefault(cid, m)
            by_module.setdefault(name, []).append((idx, inp, dict(mod, src=m)))

    out = {}
    stats = {"modules": 0, "skipped_zero": 0, "ranks": [], "kept": [], "unsupported": problems,
             "shape_mismatch": []}
    total = len(by_module)
    for n, (m, entries) in enumerate(sorted(by_module.items())):
        if progress and n % 25 == 0:
            progress(n, total)
        parts = []
        for idx, inp, mod in entries:
            s = strength(inp, mod["src"])
            if s == 0:
                stats["skipped_zero"] += 1
                continue
            up, down = _scaled_factors(mod, s)
            parts.append((up.to(device), down.to(device), mod))
        if not parts:
            continue
        ref = parts[0][2]
        shapes = {(tuple(p[2]["up"].shape[:1]) + tuple(p[2]["down"].shape[1:])) for p in parts}
        if len(shapes) > 1:
            stats["shape_mismatch"].append(m)
            raise MergeError(f"{m}: the LoRAs disagree on this module's shape {sorted(shapes)}; "
                             "they are not for the same model.")
        if method in ("concat", "svd") or len(parts) == 1 and method in ("ties", "dare"):
            up = torch.cat([p[0] for p in parts], 1)
            down = torch.cat([p[1] for p in parts], 0)
            if method != "concat" and (rank is not None and down.shape[0] > rank or energy is not None):
                up, down, kept = _svd_factors(up, down, rank, energy)
                stats["kept"].append(kept)
        else:
            deltas = [p[0] @ p[1] for p in parts]
            if method == "ties":
                delta = _ties_dense(deltas, density, sign_vote=True, average=average)
            else:
                delta = _dare_dense(deltas, density, sign_vote, average, seed + n)
            target = rank if rank is not None else sum(p[1].shape[0] for p in parts)
            up, down, kept = _svd_dense(delta, target, energy)
            stats["kept"].append(kept)
        up, down = _reshape(up.cpu(), down.cpu(), ref)
        r = down.shape[0]
        down_s, up_s = next((d, u) for d, u, f in _DOWN_UP if f == ref["fmt"])
        out[m + down_s] = down
        out[m + up_s] = up
        out[m + ".alpha"] = torch.tensor(float(r))
        stats["modules"] += 1
        stats["ranks"].append(r)

    # Dense diffs (full weight / bias changes) add up exactly.
    for idx, (inp, _modules, dense, _meta) in enumerate(loaded):
        for k, t in dense.items():
            module = k.rsplit(".", 1)[0]
            s = strength(inp, module)
            if s == 0:
                continue
            out[k] = out[k] + t.float() * s if k in out else t.float() * s
    # Unsupported modules of a single LoRA are copied as they are under concat.
    if method == "concat":
        for idx, (inp, _modules, _dense, _meta) in enumerate(loaded):
            if not any(inp["name"] == p[0] for p in problems):
                continue
            from safetensors import safe_open
            with safe_open(inp["path"], framework="pt", device="cpu") as f:
                bad = [u for n2, u in problems if n2 == inp["name"]][0]
                for k in f.keys():
                    if any(k.startswith(b + ".") for b in bad):
                        if k in out:
                            raise MergeError(f"{k}: two LoRAs have a LoHa / LoKr / DoRA module here; "
                                             "they cannot be stacked.")
                        out[k] = f.get_tensor(k)
                        stats.setdefault("copied", 0)
                        stats["copied"] = stats.get("copied", 0) + 1
    if progress:
        progress(total, total)
    return out, stats, [m for _i, _mo, _d, m in loaded]


def save(tensors, path, dtype="fp16", metadata=None):
    import torch
    from safetensors.torch import save_file
    cast = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    out = {}
    for k, t in tensors.items():
        out[k] = t.to(torch.float32 if k.endswith(".alpha") else cast).contiguous()
    tmp = path + ".part"
    save_file(out, tmp, metadata={k: str(v) for k, v in (metadata or {}).items()})
    os.replace(tmp, path)
    return os.path.getsize(path)


META_MODES = ("new", "new_no_name", "merge", "save_all", "first")

# What "new" keeps from the first LoRA: what loaders and sites read to know what it is for.
_MINIMUM_META = ("ss_network_module", "ss_v2", "ss_sd_model_name", "ss_base_model_version",
                 "modelspec.architecture", "modelspec.implementation", "modelspec.sai_model_spec")
# Values that describe the old file and would be wrong for the new one.
_STALE_META = ("sshs_model_hash", "sshs_legacy_hash", "modelspec.hash_sha256", "ss_network_dim",
               "ss_network_alpha", "modelspec.title", "modelspec.date")


def _json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return None
    return value


def _merge_tags(metas):
    """ss_tag_frequency of every LoRA together: {dataset folder: {tag: count}},
    counts of a folder found in several LoRAs added up."""
    out = {}
    for m in metas:
        freq = _json(m.get("ss_tag_frequency"))
        if not isinstance(freq, dict):
            continue
        for folder, tags in freq.items():
            if not isinstance(tags, dict):
                continue
            into = out.setdefault(folder, {})
            for tag, n in tags.items():
                try:
                    into[tag] = into.get(tag, 0) + int(n)
                except (TypeError, ValueError):
                    pass
    return out


def build_metadata(input_metas, recipe, ranks, name, mode="new", dtype="fp16", inputs=None):
    """The new file's metadata, as SuperMerger offers it:
    new          only what says what the LoRA is for, from the first LoRA
    new_no_name  the same, without ss_output_name
    merge        the first LoRA's metadata, every LoRA's metadata kept whole
                 (sshs_cp0, sshs_cp1...), and the tag frequencies of all of them
    save_all     the first LoRA's metadata and every LoRA's kept whole, tags not merged
    first        the first LoRA's metadata as it is
    In every mode rank, alpha, precision, name and the merge recipe describe the new file."""
    mode = mode if mode in META_MODES else "new"
    metas = [dict(m or {}) for m in input_metas] or [{}]
    first = metas[0]
    if mode in ("new", "new_no_name"):
        meta = {k: first[k] for k in _MINIMUM_META if k in first}
        for m in metas[1:]:
            for k in _MINIMUM_META:
                if k in m and k not in meta:
                    meta[k] = m[k]
    else:
        meta = dict(first)
    if mode in ("merge", "save_all"):
        for i, m in enumerate(metas):
            keep = dict(m)
            if inputs and i < len(inputs):
                inp = inputs[i]
                keep["sshs_ratio"] = f"{inp.get('te', 1):g},{inp.get('unet', 1):g}"
                if inp.get("lbw"):
                    keep["sshs_blocks"] = ",".join(str(w) for w in inp["lbw"])
                keep.setdefault("ss_output_name", inp.get("name", ""))
            meta[f"sshs_cp{i}"] = json.dumps(keep, ensure_ascii=False)
    if mode == "merge":
        tags = _merge_tags(metas)
        if tags:
            meta["ss_tag_frequency"] = json.dumps(tags, ensure_ascii=False)
    module = next((m["ss_network_module"] for m in metas if m.get("ss_network_module")), None)
    if module and module in ("networks.lora", "lycoris.kohya"):
        meta["ss_network_module"] = module
    elif mode in ("new", "new_no_name"):
        meta.pop("ss_network_module", None)
    for k in _STALE_META:
        meta.pop(k, None)
    r = max(ranks) if ranks else 0
    meta.update({
        "ss_network_dim": str(r),
        "ss_network_alpha": str(r),
        "ss_mixed_precision": dtype,
        "lora_mixer_merge": json.dumps(recipe, ensure_ascii=False),
        "modelspec.title": name,
        "modelspec.date": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })
    if mode == "new_no_name":
        meta.pop("ss_output_name", None)
    else:
        meta["ss_output_name"] = name
    return {k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for k, v in meta.items()}


def check_exact(tensors, inputs, sample=12):
    """Largest relative error between the merged file and the weighted sum of
    the inputs over a few modules (concat should give ~1e-6)."""
    import torch
    loaded = [(inp, {canonical(k): dict(v, src=k) for k, v in read_lora(inp["path"])[0].items()}) for inp in inputs]
    names = sorted({k[: -len(".alpha")] for k in tensors if k.endswith(".alpha")})
    step = max(1, len(names) // sample)
    worst = 0.0
    for m in names[::step]:
        down_s, up_s = None, None
        for d, u, _f in _DOWN_UP:
            if m + d in tensors:
                down_s, up_s = d, u
                break
        if down_s is None:
            continue
        got = _flat(tensors[m + up_s].float()) @ _flat(tensors[m + down_s].float())
        want = torch.zeros_like(got)
        cid = canonical(m)
        for inp, mods in loaded:
            if cid not in mods:
                continue
            src = mods[cid]
            block = block_of_module(src["src"], inp.get("family"))
            base = inp["te"] if block == "BASE" else inp["unet"]
            w = (inp.get("weights") or {}).get(block, 1.0) if block is not None else 1.0
            up, down = _scaled_factors(src, base * float(w))
            want += up @ down
        denom = float(want.norm()) or 1.0
        worst = max(worst, float((got - want).norm()) / denom)
    return worst
