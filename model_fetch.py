"""
model_fetch.py — download / locate the diffusion model with honest progress.

Only the half-precision (fp16) weight files are fetched — about half the size
of the full checkpoint. They are upcast to float32 at load time, which is the
safe precision on Apple's MPS backend.

Progress lines are printed as  "[dl] <got>/<total> MB"  so the GUI can show a
real progress bar. Bytes are measured on disk (finished blobs + *.incomplete
files + the hf-xet chunk cache), so the bar moves even with the xet backend.
"""

import os
import threading

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# key -> settings shared by the engine and the GUI
MODELS = {
    "turbo": {
        "id": "stabilityai/sd-turbo",
        "variant": "fp16",
        "approx_mb": 2590,
        "label": "SD-Turbo (fast)",
    },
    "classic": {
        "id": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "variant": "fp16",
        "approx_mb": 2140,
        "label": "Stable Diffusion 1.5 (classic)",
    },
}
DEFAULT_KEY = "turbo"


def resolve(key_or_id):
    """Accept a MODELS key or a raw Hugging Face id."""
    if key_or_id in MODELS:
        return MODELS[key_or_id]
    for m in MODELS.values():
        if m["id"] == key_or_id:
            return m
    return {"id": key_or_id, "variant": None, "approx_mb": 4000, "label": key_or_id}


def _hub_cache():
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return HF_HUB_CACHE
    except Exception:
        return os.path.expanduser("~/.cache/huggingface/hub")


def _xet_cache():
    try:
        from huggingface_hub.constants import HF_XET_CACHE
        return HF_XET_CACHE
    except Exception:
        return os.path.join(os.path.dirname(_hub_cache()), "xet")


def repo_dir(model_id):
    return os.path.join(_hub_cache(), "models--" + model_id.replace("/", "--"))


def _patterns(variant):
    pats = ["model_index.json", "*/config.json", "*.json", "*.txt",
            "scheduler/*", "tokenizer/*", "feature_extractor/*"]
    if variant:
        pats += [f"unet/*.{variant}.safetensors",
                 f"text_encoder/*.{variant}.safetensors",
                 f"vae/*.{variant}.safetensors"]
    else:
        pats += ["unet/*.safetensors", "text_encoder/*.safetensors",
                 "vae/*.safetensors"]
    return pats


def _local(m, variant):
    from huggingface_hub import snapshot_download
    try:
        p = snapshot_download(m["id"], allow_patterns=_patterns(variant),
                              ignore_patterns=None if variant else ["*.fp16.*", "*.non_ema.*", "*.ema.*"],
                              local_files_only=True)
    except Exception:
        return None
    suffix = f".{variant}.safetensors" if variant else ".safetensors"
    for sub in ("unet", "text_encoder", "vae"):
        d = os.path.join(p, sub)
        if not os.path.isdir(d) or not any(
                f.endswith(suffix) and (variant or ".fp16." not in f)
                for f in os.listdir(d)):
            return None
    return p


def local_path(m):
    """Return (snapshot folder, variant) if the model is fully on disk, else
    (None, None). Full-precision weights left by older versions are reused."""
    if m.get("variant"):
        p = _local(m, m["variant"])
        if p:
            return p, m["variant"]
    p = _local(m, None)
    return (p, None) if p else (None, None)


def is_cached(key_or_id):
    return local_path(resolve(key_or_id))[0] is not None


def _dir_bytes(path):
    total = 0
    if not os.path.isdir(path):
        return 0
    for root, _d, files in os.walk(path):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if not os.path.islink(fp):
                    # real bytes on disk: downloaders pre-size files sparsely,
                    # so st_size would jump to 100 % before data arrives
                    st = os.stat(fp)
                    total += min(st.st_size, st.st_blocks * 512)
            except OSError:
                pass
    return total


def ensure(key_or_id, log=print):
    """Make sure the model is on disk; download with progress if needed.
    Returns (local snapshot path, weight variant or None)."""
    m = resolve(key_or_id)
    p, variant = local_path(m)
    if p:
        log("[i] AI model found on this Mac — loading (no download needed)…")
        return p, variant

    from huggingface_hub import snapshot_download
    log(f"[i] first run: downloading the AI model (~{m['approx_mb'] / 1000:.1f} GB). "
        f"This happens once — every later run skips it.")
    blobs = os.path.join(repo_dir(m["id"]), "blobs")
    xet = _xet_cache()
    base = _dir_bytes(blobs) + _dir_bytes(xet)
    stop = threading.Event()

    def monitor():
        last = -1
        while not stop.is_set():
            got = (_dir_bytes(blobs) + _dir_bytes(xet) - base) / 1048576.0
            got = int(max(0, min(got, m["approx_mb"])))
            if got != last:
                log(f"[dl] {got}/{m['approx_mb']} MB")
                last = got
            stop.wait(1.5)

    t = threading.Thread(target=monitor, daemon=True)
    t.start()
    err = None
    for attempt in range(1, 4):          # resume-safe retries
        try:
            p = snapshot_download(m["id"], allow_patterns=_patterns(m["variant"]))
            err = None
            break
        except Exception as e:           # network hiccup -> retry, resumes
            err = e
            log(f"[!] download interrupted ({type(e).__name__}) — retry {attempt}/3…")
    stop.set()
    t.join(timeout=3)
    if err is not None:
        raise RuntimeError(
            "Could not download the AI model. Check the internet connection "
            f"and try again — it resumes where it stopped. ({err})")
    log(f"[dl] {m['approx_mb']}/{m['approx_mb']} MB")
    log("[i] download complete.")
    return p, m["variant"]


if __name__ == "__main__":
    import sys
    print(ensure(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_KEY))
