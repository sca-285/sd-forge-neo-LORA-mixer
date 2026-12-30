"""The LoRA list the widget picks from, read through the WebUI's own LoRA page.

Going through the Extra Networks page keeps names, aliases, previews and user
metadata exactly as each WebUI (Forge, reForge, Neo) shows them in its sidebar.

With thousands of LoRAs the slow parts are reading every file's header (for
its architecture) and its .civitai.info. Those results are kept on disk, keyed
by file size and mtime, so only new or changed files are read again, and the
reads that remain run in parallel. Previews are served as small cached
thumbnails instead of the full-size images.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

from . import blocks

_lock = threading.Lock()
_cache = None
_last_good = None            # the last complete list, served while the WebUI rescans
complete = True              # whether the list build() returned last was complete
_thumb_paths = {}            # key -> preview image path; the only files /thumb serves

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
META_FILE = os.path.join(CACHE_DIR, "catalog_meta.json")
THUMB_DIR = os.path.join(CACHE_DIR, "thumbs")
THUMB_SIZE = 192             # px, the long side; sharp in the list (40px) and the grid view
META_VERSION = 1

_JS_STRING = re.compile(r'^"((?:[^"\\]|\\.)*)"')


def _unquote_js(s):
    return s.replace('\\"', '"').replace("\\\\", "\\")


def _tag_name(item):
    """The name the sidebar writes into <lora:NAME:...> for this item."""
    prompt = item.get("prompt") or ""
    m = _JS_STRING.match(prompt)
    if m:
        text = _unquote_js(m.group(1))
        m2 = re.match(r"<lora:(.*?):", text)
        if m2:
            return m2.group(1)
    return item.get("name")


def _split_words(text):
    return [w.strip() for w in re.split(r"[,\n]", text or "") if w.strip()]


def _civitai_file(path):
    base = os.path.splitext(path)[0]
    for ext in (".civitai.info", ".info"):
        f = base + ext
        if os.path.isfile(f):
            return f
    return None


def _civitai_words(info_file):
    """trainedWords from a Civitai Helper / civitai info file next to the LoRA."""
    if not info_file:
        return []
    try:
        with open(info_file, "r", encoding="utf8") as fh:
            data = json.load(fh)
        out = []
        for w in data.get("trainedWords") or []:
            out += _split_words(w) if isinstance(w, str) else []
        return out
    except Exception:
        return []


def _stat(path):
    try:
        st = os.stat(path)
        return st.st_mtime_ns, st.st_size
    except OSError:
        return 0, 0


def _load_meta():
    try:
        with open(META_FILE, "r", encoding="utf8") as fh:
            data = json.load(fh)
        if data.get("v") == META_VERSION:
            return data.get("files") or {}
    except Exception:
        pass
    return {}


def _save_meta(files):
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = META_FILE + ".tmp"
        with open(tmp, "w", encoding="utf8") as fh:
            json.dump({"v": META_VERSION, "files": files}, fh, ensure_ascii=False)
        os.replace(tmp, META_FILE)
    except Exception as e:
        print(f"[LoRA Mixer] could not write {META_FILE}: {e}")


def _file_meta(path, old):
    """{m, s, arch, ci, cim, words} for one LoRA file, reusing `old` when nothing changed."""
    m, s = _stat(path)
    ci = _civitai_file(path)
    cim = _stat(ci)[0] if ci else 0
    if old and old.get("m") == m and old.get("s") == s and old.get("ci") == ci and old.get("cim") == cim \
            and "fam" in old:
        return old
    same = old and old.get("m") == m and old.get("s") == s
    arch = old.get("arch") if same else blocks.lora_arch_of_file(path)
    fam = old.get("fam") if same and "fam" in old else (blocks.lora_dit_family_of_file(path) if arch == "dit" else None)
    return {"m": m, "s": s, "arch": arch, "fam": fam, "ci": ci, "cim": cim, "words": _civitai_words(ci)}


def _lora_page():
    from modules import ui_extra_networks
    for page in ui_extra_networks.extra_pages:
        if getattr(page, "extra_networks_tabname", "") == "lora" or getattr(page, "name", "") == "lora":
            return page
    return None


def _root_dirs():
    """The LoRA folders. reForge's --lora-dir takes several paths (a list), and
    reForge lists its folders in model_dirs.lora_dirs()."""
    from modules import shared
    dirs = []
    for value in (getattr(shared.cmd_opts, "lora_dir", None), getattr(shared.cmd_opts, "lora_dirs", None)):
        if isinstance(value, (list, tuple)):
            dirs += list(value)
        elif value:
            dirs.append(value)
    try:
        from modules import model_dirs
        dirs += list(model_dirs.lora_dirs())
    except Exception:
        pass
    out = []
    for d in dirs:
        if isinstance(d, str) and d:
            d = os.path.abspath(d)
            if d not in out:
                out.append(d)
    return out


def _folder(path, roots):
    ap = os.path.abspath(path)
    for r in roots:
        if ap.startswith(r + os.sep):
            return os.path.dirname(os.path.relpath(ap, r)).replace(os.sep, "/")
    return ""


def _preview_file(preview_url):
    """The image file behind the sidebar's ./sd_extra_networks/thumb?filename=... link."""
    if not preview_url or preview_url.startswith("data:"):
        return None
    try:
        q = parse_qs(urlparse(preview_url).query)
        f = (q.get("filename") or [None])[0]
    except Exception:
        return None
    return f if f and os.path.isfile(f) else None


def _thumb_key(path):
    return hashlib.sha1(os.path.abspath(path).encode("utf8", "surrogateescape")).hexdigest()[:20]


def _networks(page):
    import sys
    # The page's own module has the host's `networks` imported.
    return getattr(sys.modules.get(type(page).__module__), "networks", None)


def _items_once(page, networks):
    if networks is not None:
        names = list(networks.available_networks)
    else:
        names = [it["name"] for it in page.list_items()]
    items = []
    for index, name in enumerate(names):
        try:
            item = page.create_item(name, index, enable_filter=False)
        except TypeError:
            item = page.create_item(name, index)
        except Exception:
            item = None
        if item:
            items.append(item)
    return names, items


def _items(page):
    """The page's items, read when the WebUI's LoRA list is not being rebuilt.

    The Lora extension's list_available_networks() empties the list and then
    rescans the folders (sidebar refresh, an unknown name in a prompt, ...);
    read during that and the list comes back empty or cut short. So: wait for
    a list, and read again when it changed or lost items while being read.
    """
    networks = _networks(page)
    names, items = [], []
    for attempt in range(8):
        before = len(networks.available_networks) if networks is not None else None
        if before == 0:
            time.sleep(1.0)
            continue
        names, items = _items_once(page, networks)
        after = len(networks.available_networks) if networks is not None else None
        if names and before == after == len(names) and len(items) >= 0.98 * len(names):
            return items, True
        time.sleep(0.5 + attempt * 0.5)
    return items, False


def build(refresh=False):
    """[{name, tag, folder, preview, weight, triggers, sd, hash, arch, mt}], cached."""
    global _cache, _last_good, complete
    with _lock:
        if _cache is not None and not refresh:
            return _cache
        page = _lora_page()
        if page is None:
            return []
        if refresh:
            try:
                page.refresh()
            except Exception:
                pass
        from modules import shared
        default_w = float(getattr(shared.opts, "extra_networks_default_multiplier", 1.0) or 1.0)
        roots = _root_dirs()
        items, ok = _items(page)

        old_meta = _load_meta()
        paths = [os.path.abspath(it["filename"]) if it.get("filename") else "" for it in items]
        with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as pool:
            metas = list(pool.map(lambda p: _file_meta(p, old_meta.get(p)) if p else {}, paths))
        new_meta = {p: m for p, m in zip(paths, metas) if p}
        if new_meta != old_meta:
            _save_meta(new_meta)

        out, thumbs = [], {}
        for item, path, meta in zip(items, paths, metas):
            um = item.get("user_metadata") or {}
            triggers = _split_words(um.get("activation text", ""))
            seen = {t.lower() for t in triggers}
            for w in meta.get("words") or []:
                if w.lower() not in seen:
                    seen.add(w.lower())
                    triggers.append(w)
            try:
                weight = float(um.get("preferred weight") or 0) or default_w
            except (TypeError, ValueError):
                weight = default_w
            preview = item.get("preview") or ""
            pfile = _preview_file(preview)
            if pfile:
                key = _thumb_key(pfile)
                thumbs[key] = pfile
                preview = f"./lora-mixer/thumb?k={key}&v={_stat(pfile)[0]}"
            sd = um.get("sd version") or ""
            out.append({
                "name": item.get("name"),
                "tag": _tag_name(item),
                "folder": _folder(path, roots),
                "preview": preview,
                "weight": weight,
                "triggers": triggers,
                "sd": "" if sd == "Unknown" else sd,
                "hash": item.get("shorthash") or "",
                "arch": meta.get("arch"),
                "fam": meta.get("fam"),
                "mt": int((meta.get("m") or 0) // 1_000_000_000),
            })
        out.sort(key=lambda x: (x["folder"].lower(), x["name"].lower()))
        _thumb_paths.update(thumbs)
        # An incomplete list (the WebUI was rescanning its folders) is never kept:
        # the last complete one is served instead, or this one until the next request.
        if ok and out:
            _cache = _last_good = out
            complete = True
            return out
        _cache = None
        complete = False
        print(f"[LoRA Mixer] the WebUI was rescanning the LoRA folders; read {len(out)} LoRAs, will read again.")
        if _last_good is not None:
            return _last_good
        return out


_MODEL_EXT = (".safetensors", ".pt", ".ckpt")


def warm_up():
    """Read the LoRA files' headers and .civitai.info in the background, so the
    first Add LoRA does not wait for them. Only files are read here: the list
    itself comes from the WebUI when it is asked for, never while it starts."""
    def run():
        try:
            roots = _root_dirs()
            paths = []
            for root in roots:
                for dirpath, _dirs, files in os.walk(root, followlinks=True):
                    paths += [os.path.join(dirpath, f) for f in files if f.lower().endswith(_MODEL_EXT)]
            old = _load_meta()
            with ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4) * 2)) as pool:
                metas = list(pool.map(lambda p: _file_meta(p, old.get(p)), paths))
            new = dict(old)
            new.update(zip(paths, metas))
            if new != old:
                _save_meta(new)
        except Exception as e:
            print(f"[LoRA Mixer] could not read the LoRA files: {e}")
    threading.Thread(target=run, name="lora-mixer-warm-up", daemon=True).start()


def thumbnail(key):
    """(bytes, media type) of a small preview for a key from build(), or None."""
    src = _thumb_paths.get(key)
    if not src or not os.path.isfile(src):
        return None
    out = os.path.join(THUMB_DIR, key + ".webp")
    if os.path.isfile(out) and _stat(out)[0] >= _stat(src)[0]:
        with open(out, "rb") as fh:
            return fh.read(), "image/webp"
    try:
        from PIL import Image
        with Image.open(src) as im:
            im.seek(0)                      # first frame of a GIF / animated WebP
            im.thumbnail((THUMB_SIZE, THUMB_SIZE))
            im = im.convert("RGBA" if im.mode in ("RGBA", "LA", "P") else "RGB")
            buf = io.BytesIO()
            im.save(buf, "WEBP", quality=82, method=4)
        data = buf.getvalue()
    except Exception:
        # Not an image PIL can read (or no PIL): hand over the original.
        with open(src, "rb") as fh:
            data = fh.read()
        ext = os.path.splitext(src)[1].lower().lstrip(".")
        return data, {"jpg": "image/jpeg"}.get(ext, f"image/{ext or 'png'}")
    try:
        os.makedirs(THUMB_DIR, exist_ok=True)
        tmp = f"{out}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, out)
    except Exception:
        pass
    return data, "image/webp"


def path_of(name):
    """The file of a LoRA as the mixer names it (its <lora:...> name), or None."""
    page = _lora_page()
    networks = _networks(page) if page is not None else None
    if networks is None:
        return None
    for table in ("available_network_aliases", "available_networks"):
        on_disk = getattr(networks, table, {}).get(name)
        if on_disk is not None and getattr(on_disk, "filename", None):
            return on_disk.filename
    low = str(name).lower()
    for table in ("available_network_aliases", "available_networks"):
        for key, on_disk in getattr(networks, table, {}).items():
            if str(key).lower() == low and getattr(on_disk, "filename", None):
                return on_disk.filename
    return None


def find_on_disk(name):
    """A LoRA file named `name` (its file name without extension) in the LoRA
    folders, for when the WebUI's list has not caught up with a new or renamed file."""
    low = str(name).lower()
    for root in _root_dirs():
        for folder, _dirs, files in os.walk(root, followlinks=True):
            for f in files:
                stem, ext = os.path.splitext(f)
                if ext.lower() in (".safetensors", ".pt", ".ckpt") and stem.lower() == low:
                    return os.path.join(folder, f)
    return None


def invalidate():
    """Make the next list request read the folders again (a new file was saved)."""
    global _cache
    with _lock:
        _cache = None
    page = _lora_page()
    networks = _networks(page) if page is not None else None
    try:
        if networks is not None:
            networks.list_available_networks()
    except Exception as e:
        print(f"[LoRA Mixer] could not refresh the LoRA list: {e}")
