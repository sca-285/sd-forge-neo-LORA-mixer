"""Block-weight presets the user saves from the editor.

Kept in user_presets.json next to the extension (not tracked by git, so an
update keeps them): [{"name", "family", "values"}]. One name may hold values
for several layouts (SDXL and Flux, say), like the built-in presets.
"""

from __future__ import annotations

import json
import os
import threading

FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "user_presets.json")
MAX_NAME = 60

_lock = threading.Lock()
_cache = {"mtime": None, "items": []}


class PresetError(Exception):
    pass


def load():
    """[{"name", "family", "values"}], read again when the file changes."""
    try:
        mtime = os.path.getmtime(FILE)
    except OSError:
        return []
    with _lock:
        if _cache["mtime"] != mtime:
            try:
                with open(FILE, encoding="utf-8") as f:
                    data = json.load(f)
                items = []
                for p in data if isinstance(data, list) else []:
                    if isinstance(p, dict) and isinstance(p.get("name"), str) and isinstance(p.get("family"), str) \
                            and isinstance(p.get("values"), list):
                        items.append({"name": p["name"], "family": p["family"],
                                      "values": [float(v) for v in p["values"]]})
            except Exception as e:
                print(f"[LoRA Mixer] could not read {FILE}: {e}")
                items = []
            _cache.update(mtime=mtime, items=items)
        return [dict(p) for p in _cache["items"]]


def _write(items):
    tmp = FILE + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    os.replace(tmp, FILE)


def save(name, family, values, builtin_names, layouts):
    name = " ".join(str(name or "").split())[:MAX_NAME]
    if not name:
        raise PresetError("Give the preset a name.")
    if any(c in name for c in "<>:,*="):
        raise PresetError("A preset name cannot hold < > : , * or =, which the prompt syntax uses.")
    from .blocks import _key
    if _key(name) in {_key(n) for n in builtin_names}:
        raise PresetError(f"\"{name}\" is a built-in preset. Choose another name.")
    names = layouts.get(family)
    if not names:
        raise PresetError(f"Unknown block layout: {family}.")
    try:
        values = [round(float(v), 4) for v in values]
    except (TypeError, ValueError):
        raise PresetError("The values must be numbers.")
    if len(values) != len(names):
        raise PresetError(f"{len(values)} values for a layout of {len(names)} blocks.")
    items = [p for p in load() if not (p["name"].lower() == name.lower() and p["family"] == family)]
    items.append({"name": name, "family": family, "values": values})
    _write(items)
    return name


def delete(name, family=None):
    items = load()
    keep = [p for p in items if not (p["name"].lower() == str(name).lower() and (family is None or p["family"] == family))]
    if len(keep) == len(items):
        raise PresetError(f"No saved preset named \"{name}\".")
    _write(keep)
