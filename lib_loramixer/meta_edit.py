"""Read and change a LoRA file's metadata by hand.

Three places a LoRA's information lives:
- the .safetensors header ("__metadata__": training info, name, tags...),
- the WebUI's card file next to it (<name>.json: description, activation text,
  preferred weight, negative text, notes, sd version),
- the file name itself (with the preview, .json and .civitai.info beside it).

Writing the header rewrites the file (the tensor bytes are copied unchanged).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import threading

from . import catalog

CARD_KEYS = ("description", "activation text", "preferred weight", "negative text", "notes", "sd version")
SIDE_EXTS = (".json", ".civitai.info", ".preview.png", ".png", ".jpg", ".jpeg", ".webp", ".preview.jpg",
             ".preview.jpeg", ".preview.webp", ".txt")
_lock = threading.Lock()


class MetaError(Exception):
    pass


def _path(name):
    path = catalog.path_of(name)
    if not path or not os.path.isfile(path):
        catalog.invalidate()             # renamed or moved outside the WebUI since its last scan
        path = catalog.path_of(name)
    if not path or not os.path.isfile(path):
        path = catalog.find_on_disk(name)   # the WebUI's list may refresh later (Forge Neo)
    if not path or not os.path.isfile(path):
        raise MetaError(f"{name}: file not found.")
    if not path.lower().endswith(".safetensors"):
        raise MetaError(f"{name}: only .safetensors files can be edited here.")
    return path


def _read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise MetaError("Not a safetensors file.")
        n = struct.unpack("<Q", raw)[0]
        if n > 100 * 1024 * 1024:
            raise MetaError("Header too large; not a safetensors file?")
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


def _card_path(path):
    return os.path.splitext(path)[0] + ".json"


def read(name, path=None):
    path = path or _path(name)
    header, _ = _read_header(path)
    meta = header.get("__metadata__") or {}
    card = {}
    cp = _card_path(path)
    if os.path.isfile(cp):
        try:
            with open(cp, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                card = data
        except Exception:
            pass
    return {
        "name": name, "file": os.path.basename(path), "folder": os.path.dirname(path),
        "size": os.path.getsize(path),
        "metadata": {str(k): str(v) for k, v in meta.items()},
        "card": {k: card.get(k, "") for k in CARD_KEYS},
        "card_extra": {k: v for k, v in card.items() if k not in CARD_KEYS},
    }


def _write_header(path, metadata, backup):
    header, data_start = _read_header(path)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    else:
        header.pop("__metadata__", None)
    blob = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)          # keep the data 8-byte aligned, as safetensors writes it
    tmp = path + ".part"
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(blob)))
        dst.write(blob)
        src.seek(data_start)
        shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
    if backup:
        bak = path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
    try:
        os.replace(tmp, path)
    except PermissionError:
        os.remove(tmp)
        raise MetaError("The file is in use (Windows keeps a loaded LoRA open). Generate once without it, "
                        "or restart the WebUI, then save again.")


def _rename(path, new_stem):
    new_stem = new_stem.strip()
    if not new_stem or any(c in new_stem for c in '\\/:*?"<>|') or new_stem in (".", ".."):
        raise MetaError("Invalid file name.")
    folder = os.path.dirname(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    if new_stem == stem:
        return path
    target = os.path.join(folder, new_stem + ".safetensors")
    if os.path.exists(target):
        raise MetaError(f"{new_stem}.safetensors already exists in that folder.")
    moves = [(path, target)]
    for ext in SIDE_EXTS:
        side = os.path.join(folder, stem + ext)
        if os.path.isfile(side):
            dest = os.path.join(folder, new_stem + ext)
            if os.path.exists(dest):
                raise MetaError(f"{new_stem}{ext} already exists in that folder.")
            moves.append((side, dest))
    done = []
    try:
        for a, b in moves:
            os.rename(a, b)
            done.append((a, b))
    except OSError as e:
        for a, b in reversed(done):
            try:
                os.rename(b, a)
            except OSError:
                pass
        raise MetaError(f"Could not rename: {e}")
    return target


def write(body):
    """body: {name, metadata: {key: value} (the whole header metadata), card: {...},
    file_name (without extension), backup}. Returns the new read()."""
    name = body.get("name")
    with _lock:
        path = _path(name)
        if "metadata" in body:
            meta = body.get("metadata")
            if not isinstance(meta, dict):
                raise MetaError("metadata must be an object.")
            header, _ = _read_header(path)
            old = header.get("__metadata__") or {}
            if {str(k): str(v) for k, v in meta.items()} != old:
                _write_header(path, meta, bool(body.get("backup")))
        if isinstance(body.get("card"), dict):
            cp = _card_path(path)
            card = {}
            if os.path.isfile(cp):
                try:
                    with open(cp, encoding="utf-8") as f:
                        card = json.load(f) or {}
                except Exception:
                    card = {}
            for k in CARD_KEYS:
                if k in body["card"]:
                    v = body["card"][k]
                    if k not in card and (v is None or str(v).strip() in ("", "0")):
                        continue                 # leave unset what was never set
                    if k == "preferred weight":
                        try:
                            v = float(v) if str(v).strip() else 0
                        except ValueError:
                            raise MetaError("Preferred weight must be a number.")
                    card[k] = v
            if any(str(v).strip() and v != 0 for v in card.values()) or os.path.isfile(cp):
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump(card, f, ensure_ascii=False, indent=4)
        new_name = name
        stem = (body.get("file_name") or "").strip()
        if stem:
            new_path = _rename(path, stem)
            if new_path != path:
                path = new_path
                new_name = os.path.splitext(os.path.basename(new_path))[0]
    catalog.invalidate()
    return new_name, path
