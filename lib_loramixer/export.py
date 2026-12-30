"""The WebUI side of Merge & export: turns the mixer's rows into merge inputs,
runs lib_loramixer.merge and saves the file next to the other LoRAs."""

from __future__ import annotations

import os
import re
import threading
import time

from . import blocks, catalog, hook, merge, tags

_lock = threading.Lock()
progress = {"running": False, "done": 0, "total": 0, "stage": ""}

METHODS = ("concat", "svd", "ties", "dare")
DTYPES = ("fp16", "bf16", "fp32")


class ExportError(Exception):
    pass


def _clean_name(name):
    name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", "_", str(name or "").strip()).strip(" .")
    if name.lower().endswith(".safetensors"):
        name = name[: -len(".safetensors")]
    return name[:150]


def _clean_folder(folder):
    parts = [p for p in re.split(r"[\\/]+", str(folder or "").strip()) if p not in ("", ".", "..")]
    return os.path.join(*[_clean_name(p) for p in parts]) if parts else ""


def _float(body, key, default, lo=None, hi=None):
    try:
        v = float(body.get(key, default))
    except (TypeError, ValueError):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def inputs_from_state(state, bake=True):
    """[{path, name, te, unet, weights, family}] for the rows that are on."""
    current = hook.current_family()          # also registers a transformer model's layout
    rows = [r for r in state["items"] if r["on"] and not r.get("out")]
    if not rows:
        raise ExportError("No LoRA is switched on in the list.")
    out = []
    for r in rows:
        path = catalog.path_of(r["name"]) or catalog.find_on_disk(r["name"])
        if not path:
            raise ExportError(f"{r['name']}: file not found. Refresh the LoRA list and try again.")
        if not path.lower().endswith(".safetensors"):
            raise ExportError(f"{r['name']}: only .safetensors LoRAs can be merged.")
        te, unet = merge.row_strengths(r, state["split"]) if bake else (1.0, 1.0)
        weights, fam = None, None
        if bake and r.get("lbw"):
            fam, _names = blocks.family_of(r["lbw"])
            if fam is None:
                raise ExportError(f"{r['name']}: its block weights ({len(r['lbw'])} values) fit no known model. "
                                  "Select the checkpoint they were made for, then export.")
            weights = blocks.resolve(r["lbw"], fam)
        out.append({"path": path, "name": r["name"], "te": float(te), "unet": float(unet),
                    "weights": weights, "family": fam or (current if current != "other" else None),
                    "lbw": r.get("lbw")})
    return out


def run(body):
    """Body: {state, method, rank, energy, density, sign_vote, average, seed,
    dtype, name, folder, overwrite, bake, metadata, device}. Returns a summary dict."""
    state = tags.parse_state(__import__("json").dumps(body.get("state") or {}))
    method = body.get("method") if body.get("method") in METHODS else "concat"
    dtype = body.get("dtype") if body.get("dtype") in DTYPES else "fp16"
    bake = bool(body.get("bake", True))
    meta_mode = body.get("metadata") if body.get("metadata") in merge.META_MODES else "new"
    rank = int(body["rank"]) if str(body.get("rank") or "").strip().isdigit() and int(body["rank"]) > 0 else None
    energy = _float(body, "energy", 0, 0, 100) / 100.0 or None
    if method == "concat":
        rank = energy = None
    if method == "svd" and rank is None and energy is None:
        raise ExportError("SVD needs a target rank or an energy share to keep.")
    density = _float(body, "density", 90, 1, 100) / 100.0
    name = _clean_name(body.get("name"))
    if not name:
        raise ExportError("Give the new LoRA a file name.")
    roots = catalog._root_dirs()
    if not roots:
        raise ExportError("No LoRA folder found.")
    folder = os.path.join(roots[0], _clean_folder(body.get("folder")))
    path = os.path.join(folder, name + ".safetensors")
    if os.path.exists(path) and not body.get("overwrite"):
        raise ExportError(f"{name}.safetensors already exists in that folder. Choose another name or tick Overwrite.")

    if not _lock.acquire(blocking=False):
        raise ExportError("Another export is still running.")
    started = time.time()
    try:
        progress.update(running=True, done=0, total=0, stage="Reading LoRAs")
        inputs = inputs_from_state(state, bake)
        if os.path.abspath(path) in {os.path.abspath(i["path"]) for i in inputs}:
            raise ExportError("The new file would replace one of the LoRAs being merged. Choose another name.")
        device = "cpu"
        if body.get("device", "auto") != "cpu":
            try:
                import torch
                if torch.cuda.is_available():
                    device = "cuda"
            except Exception:
                pass

        def tick(done, total):
            progress.update(done=done, total=total, stage="Merging")

        try:
            tensors, stats, metas = merge.merge(
                inputs, method, rank=rank, energy=energy, density=density,
                sign_vote=bool(body.get("sign_vote", method == "ties")), average=bool(body.get("average", False)),
                seed=int(_float(body, "seed", 0)), device=device, progress=tick)
        except merge.MergeError as e:
            raise ExportError(str(e))
        if not stats["modules"]:
            raise ExportError("Nothing to save: every module had weight 0.")
        error = merge.check_exact(tensors, inputs) if method == "concat" else None
        progress.update(stage="Saving")
        recipe = {
            "method": method, "rank": rank, "energy": energy, "density": density if method in ("ties", "dare") else None,
            "baked": bake, "split": state["split"], "metadata": meta_mode,
            "loras": [{"name": i["name"], "file": os.path.basename(i["path"]), "te": i["te"], "unet": i["unet"],
                       "lbw": i["lbw"]} for i in inputs],
        }
        os.makedirs(folder, exist_ok=True)
        size = merge.save(tensors, path, dtype, merge.build_metadata(
            metas, recipe, stats["ranks"], name, meta_mode, dtype, inputs))
        catalog.invalidate()
        kept = stats["kept"]
        return {
            "ok": True, "path": path, "name": name, "size": size, "modules": stats["modules"],
            "rank_min": min(stats["ranks"]), "rank_max": max(stats["ranks"]),
            "kept_energy": (sum(kept) / len(kept)) if kept else None,
            "kept_energy_min": min(kept) if kept else None,
            "exact_error": error, "seconds": round(time.time() - started, 1), "device": device,
            "skipped_zero": stats["skipped_zero"], "copied": stats.get("copied", 0),
            "unsupported": [[n, len(u)] for n, u in stats["unsupported"]],
        }
    finally:
        progress.update(running=False, stage="")
        _lock.release()
