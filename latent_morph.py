#!/usr/bin/env python3
"""
latent_morph.py — Refik-Anadol-style latent-space morph between two paintings.

Encodes both images into Stable Diffusion's latent space, spherically
interpolates (slerp) between them frame-by-frame, and re-denoises each
interpolated latent so the model *hallucinates* the in-between imagery
instead of just cross-fading. Outputs an .mp4.

Target: MacBook (Apple Silicon / MPS). CPU also works but is slow.

CONFIG via environment variables (all optional except the two image paths):
    MORPH_IMG_A     absolute path to painting A   (required)
    MORPH_IMG_B     absolute path to painting B   (required)
    MORPH_OUT       absolute path to output .mp4  (default: ~/latent_morph.mp4)
    MORPH_MODEL     HF model id (default: stable-diffusion-v1-5/stable-diffusion-v1-5)
    MORPH_PROMPT_A  text steering the "A" end   (describe painting A for best results)
    MORPH_PROMPT_B  text steering the "B" end   (describe painting B for best results)
    MORPH_NEG       negative prompt
    MORPH_FRAMES    number of morph frames        (default: 60)
    MORPH_STEPS     denoise steps per frame       (default: 30)
    MORPH_STRENGTH  0.0=faithful .. 1.0=wild hallucination (default: 0.55)
    MORPH_GUIDANCE  classifier-free guidance      (default: 7.5)
    MORPH_SIZE      square render size in px      (default: 512, SD1.5 native)
    MORPH_FPS       output video fps              (default: 24)
    MORPH_SEED      fixed seed for temporal coherence (default: 42)
    MORPH_PINGPONG  "1" to append the reverse for a seamless loop (default: 0)

Run:  export MORPH_IMG_A=/abs/path/a.png MORPH_IMG_B=/abs/path/b.png; python3 latent_morph.py
"""

import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
import sys
import math
import gc
import time
import signal
import threading
import subprocess
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image
import imageio.v2 as imageio
from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

import functools
print = functools.partial(print, flush=True)   # so every message reaches the GUI live


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
IMG_A    = os.getenv("MORPH_IMG_A")
IMG_B    = os.getenv("MORPH_IMG_B")
OUT      = os.getenv("MORPH_OUT", os.path.expanduser("~/latent_morph.mp4"))
MODEL    = os.getenv("MORPH_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")
PROMPT_A = os.getenv("MORPH_PROMPT_A", "abstract painting, flowing organic forms, rich luminous texture")
PROMPT_B = os.getenv("MORPH_PROMPT_B", "abstract painting, flowing organic forms, rich luminous texture")
NEG      = os.getenv("MORPH_NEG", "low quality, blurry, jpeg artifacts, watermark, text, frame, border")
FRAMES   = int(os.getenv("MORPH_FRAMES", "60"))
STEPS    = int(os.getenv("MORPH_STEPS", "30"))
STRENGTH = float(os.getenv("MORPH_STRENGTH", "0.55"))
GUIDANCE = float(os.getenv("MORPH_GUIDANCE", "7.5"))
SIZE     = int(os.getenv("MORPH_SIZE", "512"))
FPS      = int(os.getenv("MORPH_FPS", "24"))
SEED     = int(os.getenv("MORPH_SEED", "42"))
INTERP   = int(os.getenv("MORPH_INTERP", "1"))
PREVIEW  = os.getenv("MORPH_PREVIEW", "")   # if set, latest frame is saved here as PNG
AUDIO    = os.getenv("MORPH_AUDIO", "")     # optional soundtrack file
VOLUME   = float(os.getenv("MORPH_VOLUME", "70"))   # 0-100
FADE     = os.getenv("MORPH_FADE", "1") == "1"      # 5 s fade in/out
PINGPONG = os.getenv("MORPH_PINGPONG", "0") == "1"

if not IMG_A or not IMG_B:
    sys.exit("ERROR: set MORPH_IMG_A and MORPH_IMG_B to absolute image paths.")
for p in (IMG_A, IMG_B):
    if not os.path.isfile(p):
        sys.exit(f"ERROR: file not found: {p}")

# Never overwrite an existing video — append a timestamp instead.
if os.path.exists(OUT):
    _root, _ext = os.path.splitext(OUT)
    OUT = f"{_root}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{_ext or '.mp4'}"

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

# float32 is the SAFE default on MPS — float16 frequently produces NaN, which
# decodes to solid black frames. Only opt into float16 if you are memory-bound
# and have verified your frames are not black.
DTYPE_NAME = os.getenv("MORPH_DTYPE", "float32")
DTYPE = torch.float16 if DTYPE_NAME == "float16" else torch.float32

# Ramp the strength: ~0 at both ends (faithful to your real paintings), peaking
# in the middle (maximum hallucination). Set to 0 for flat strength throughout.
RAMP = os.getenv("MORPH_RAMP", "1") == "1"
print(f"[i] device={DEVICE} dtype={DTYPE} model={MODEL}")
print("[i] ---------------- run configuration ----------------")
print(f"[i]   input  A : {IMG_A}")
print(f"[i]   input  B : {IMG_B}")
print(f"[i]   output   : {OUT}")
print(f"[i]   prompt A : {PROMPT_A}")
print(f"[i]   prompt B : {PROMPT_B}")
print(f"[i]   negative : {NEG}")
print(f"[i]   strength={STRENGTH}  guidance={GUIDANCE}  ramp={'on' if RAMP else 'off'}")
print(f"[i]   frames={FRAMES}  steps={STEPS}  smoothing={INTERP}x  "
      f"size={SIZE}px  fps={FPS}  seed={SEED}  pingpong={PINGPONG}")
_out_n = ((FRAMES - 1) * INTERP + 1) if (INTERP > 1 and FRAMES > 1) else FRAMES
if PINGPONG and _out_n > 2:
    _out_n = _out_n * 2 - 2
print(f"[i]   projected: {_out_n} output frames = {_out_n / float(FPS):.1f} seconds")
print("[i] ---------------------------------------------------")

# Settings sidecar: a .txt next to the video with everything needed to
# reproduce it months later.
SIDECAR = os.path.splitext(OUT)[0] + ".txt"
try:
    with open(SIDECAR, "w", encoding="utf-8") as _f:
        _f.write(
            f"Morph Studio — run settings\n"
            f"started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"input A    : {IMG_A}\n"
            f"input B    : {IMG_B}\n"
            f"output     : {OUT}\n"
            f"prompt A   : {PROMPT_A}\n"
            f"prompt B   : {PROMPT_B}\n"
            f"negative   : {NEG}\n"
            f"model      : {MODEL}\n"
            f"strength   : {STRENGTH}\n"
            f"guidance   : {GUIDANCE}\n"
            f"ramp       : {'on' if RAMP else 'off'}\n"
            f"frames     : {FRAMES}\n"
            f"steps      : {STEPS}\n"
            f"smoothing  : {INTERP}x\n"
            f"size       : {SIZE}px (longest edge)\n"
            f"fps        : {FPS}\n"
            f"seed       : {SEED}\n"
            f"pingpong   : {PINGPONG}\n"
            f"music      : {AUDIO or '(none)'}\n"
            f"volume     : {VOLUME:.0f}\n"
            f"fade       : {'on (5 s in/out)' if FADE else 'off'}\n"
            f"dtype      : {DTYPE_NAME}\n"
            f"projected  : {_out_n} frames = {_out_n / float(FPS):.1f} s\n")
    print(f"[i] settings saved -> {SIDECAR}")
except Exception as _e:
    print(f"[!] could not write settings file: {_e}")
if INTERP > 8:
    print(f"[!] smoothing {INTERP}x is very high — most of the video will be "
          f"cross-fade, not AI-painted motion. 2-6 is the useful range.")


def free_memory():
    """Release cached allocations so long renders don't exhaust unified memory."""
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


# Graceful stop: the GUI sends SIGTERM, we finish the current frame, then save
# whatever has been painted so far as an "_unfinished" video.
STOP = {"requested": False}


def _on_stop(_signum, _frame):
    if not STOP["requested"]:
        STOP["requested"] = True
        print("[!] stop requested — finishing the current frame, then saving "
              "what has been painted so far…")


signal.signal(signal.SIGTERM, _on_stop)
signal.signal(signal.SIGINT, _on_stop)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _target_dims(pa, pb, longest):
    """Common canvas for both images: aspect of the more extreme image,
    longest edge = `longest` px, both dims rounded to multiples of 8."""
    def _ar(p):
        with Image.open(p) as im:
            w, h = im.size
        return w / h
    a, b = _ar(pa), _ar(pb)
    tgt = a if abs(math.log(a)) >= abs(math.log(b)) else b
    if tgt >= 1.0:
        w, h = float(longest), longest / tgt
    else:
        w, h = longest * tgt, float(longest)
    w = max(int(round(w / 8)) * 8, 64)
    h = max(int(round(h / 8)) * 8, 64)
    return w, h


def load_fit(path, tw, th):
    """Fit an image inside tw×th preserving aspect (no cropping); pad with
    black; return [-1,1] tensor (1,3,H,W)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(tw / w, th / h)
    nw, nh = max(int(round(w * s)), 1), max(int(round(h * s)), 1)
    img = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (0, 0, 0))
    canvas.paste(img, ((tw - nw) // 2, (th - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t.to(DEVICE, DTYPE)


def slerp(t, v0, v1, dot_threshold=0.9995):
    """Spherical linear interpolation between two latent tensors."""
    v0f, v1f = v0.flatten().float(), v1.flatten().float()
    dot = torch.sum(v0f * v1f) / (v0f.norm() * v1f.norm() + 1e-8)
    if torch.abs(dot) > dot_threshold:                          # nearly colinear -> lerp
        return (1.0 - t) * v0 + t * v1
    theta0 = torch.acos(torch.clamp(dot, -1.0, 1.0))
    sin0 = torch.sin(theta0)
    s0 = torch.sin((1.0 - t) * theta0) / sin0
    s1 = torch.sin(t * theta0) / sin0
    return s0 * v0 + s1 * v1


def encode_image(vae, img_tensor, generator):
    lat = vae.encode(img_tensor).latent_dist.sample(generator=generator)
    return lat * vae.config.scaling_factor


def encode_text(pipe, prompt, neg):
    """Return (uncond_emb, text_emb) for classifier-free guidance."""
    tok = pipe.tokenizer
    te = pipe.text_encoder
    def emb(txt):
        ids = tok(txt, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(DEVICE)
        with torch.no_grad():
            return te(ids)[0]
    return emb(neg), emb(prompt)


# ----------------------------------------------------------------------------
# Load pipeline (we only borrow its components for a custom denoise loop)
# ----------------------------------------------------------------------------
def _cache_dir(model_id):
    try:
        from huggingface_hub.constants import HF_HUB_CACHE as _cache
    except Exception:
        _cache = os.path.expanduser("~/.cache/huggingface/hub")
    return os.path.join(_cache, "models--" + model_id.replace("/", "--"))


def _model_cached(model_id):
    d = os.path.join(_cache_dir(model_id), "snapshots")
    return os.path.isdir(d) and bool(os.listdir(d))


def _dir_mb(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total / 1024.0 / 1024.0


_dl_stop = threading.Event()


def _download_monitor(model_id, approx_total_mb=4000):
    """Poll the cache folder and report real megabytes on disk."""
    d = _cache_dir(model_id)
    while not _dl_stop.is_set():
        mb = _dir_mb(d) if os.path.isdir(d) else 0.0
        print(f"[dl] {mb:.0f}/{approx_total_mb} MB")
        _dl_stop.wait(2.0)


if _model_cached(MODEL):
    print("[i] AI model found on this Mac — loading (no download needed)…")
else:
    print("[i] first run: downloading the AI model (about 4 GB). This happens "
          "once — every later run skips it.")
    threading.Thread(target=_download_monitor, args=(MODEL,), daemon=True).start()

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL, torch_dtype=DTYPE, safety_checker=None, requires_safety_checker=False,
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
_dl_stop.set()
pipe = pipe.to(DEVICE)
pipe.enable_attention_slicing()
pipe.vae.enable_slicing()
print("[i] model ready — encoding your two paintings into latent space…")

vae, unet, scheduler = pipe.vae, pipe.unet, pipe.scheduler
gen = torch.Generator(device="cpu").manual_seed(SEED)   # cpu generator is portable across backends

# Encode the two anchor images into latent space (no cropping — letterboxed)
TW, TH = _target_dims(IMG_A, IMG_B, SIZE)
print(f"[i] canvas: {TW}x{TH} (longest edge {SIZE}px, aspect preserved, black letterbox)")
with torch.no_grad():
    lat_a = encode_image(vae, load_fit(IMG_A, TW, TH), gen)
    lat_b = encode_image(vae, load_fit(IMG_B, TW, TH), gen)

# Text embeddings for each end
neg_emb, emb_a = encode_text(pipe, PROMPT_A, NEG)
_,       emb_b = encode_text(pipe, PROMPT_B, NEG)

# The text encoder is no longer needed — release it to free unified memory.
pipe.text_encoder = pipe.text_encoder.to("cpu")
free_memory()

# One fixed noise tensor shared by every frame -> smooth, coherent motion
noise = torch.randn(lat_a.shape, generator=gen, device="cpu").to(DEVICE, DTYPE)


# ----------------------------------------------------------------------------
# Render frames
# ----------------------------------------------------------------------------
print(f"[i] rendering {FRAMES} frames…")
frames = []
for i in range(FRAMES):
    a = i / max(FRAMES - 1, 1)                    # 0 .. 1

    # interpolate latent (slerp) and text embedding (lerp)
    init_lat = slerp(a, lat_a, lat_b)
    text_emb = (1.0 - a) * emb_a + a * emb_b
    cfg_emb = torch.cat([neg_emb, text_emb], dim=0)

    # Strength ramp: faithful at both ends, wild in the middle.
    frame_strength = STRENGTH * math.sin(math.pi * a) if RAMP else STRENGTH

    # img2img: reset schedule each frame, seed from the strength-defined timestep
    scheduler.set_timesteps(STEPS, device=DEVICE)
    init_ts = min(int(round(STEPS * frame_strength)), STEPS)

    if init_ts <= 0:
        # No denoising at all — decode the interpolated latent directly, so the
        # first and last frames are your actual paintings.
        lat = init_lat
    else:
        t_start = max(STEPS - init_ts, 0)
        timesteps = scheduler.timesteps[t_start:]
        lat = scheduler.add_noise(init_lat, noise, timesteps[:1])

        for t in timesteps:
            model_in = torch.cat([lat] * 2)
            model_in = scheduler.scale_model_input(model_in, t)
            with torch.no_grad():
                pred = unet(model_in, t, encoder_hidden_states=cfg_emb).sample
            pred_uncond, pred_text = pred.chunk(2)
            pred = pred_uncond + GUIDANCE * (pred_text - pred_uncond)
            lat = scheduler.step(pred, t, lat).prev_sample

    if torch.isnan(lat).any():
        print("[!] NaN detected — frames will be black. This is the classic "
              "float16-on-MPS failure. Re-run with MORPH_DTYPE=float32.")

    with torch.no_grad():
        img = vae.decode(lat / vae.config.scaling_factor).sample
    img = ((img.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    img = img[0].permute(1, 2, 0).cpu().numpy()
    frames.append(img)
    if PREVIEW:
        try:
            Image.fromarray(img).save(PREVIEW + ".tmp.png")
            os.replace(PREVIEW + ".tmp.png", PREVIEW)
        except Exception:
            pass
    del lat, init_lat, text_emb, cfg_emb
    free_memory()
    print(f"[+] frame {i + 1}/{FRAMES}  (alpha={a:.2f}, strength={frame_strength:.2f})")
    if STOP["requested"]:
        print(f"[!] stopped after {len(frames)} of {FRAMES} frames.")
        break

if STOP["requested"]:
    _root, _ext = os.path.splitext(OUT)
    _new = f"{_root}_unfinished{_ext}"
    try:
        os.replace(SIDECAR, os.path.splitext(_new)[0] + ".txt")
        SIDECAR = os.path.splitext(_new)[0] + ".txt"
    except Exception:
        pass
    OUT = _new

if len(frames) < 2:
    print("[!] STOPPED_EARLY — not enough frames were painted to make a "
          "video, so nothing was saved.")
    sys.exit(0)

if INTERP > 1 and len(frames) > 1:
    print(f"[i] interpolating ×{INTERP} with eased blending for soft landings…")
    smooth = []
    for i in range(len(frames) - 1):
        f0 = frames[i].astype(np.float32)
        f1 = frames[i + 1].astype(np.float32)
        for k in range(INTERP):
            w = k / INTERP
            w = w * w * (3.0 - 2.0 * w)     # smoothstep: ease in AND out
            smooth.append(((1.0 - w) * f0 + w * f1).round().astype(np.uint8))
    smooth.append(frames[-1])
    frames = smooth

if PINGPONG:
    frames = frames + frames[-2:0:-1]

# ----------------------------------------------------------------------------
# Write video
# ----------------------------------------------------------------------------
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
imageio.mimwrite(OUT, frames, fps=FPS, codec="libx264", quality=8,
                 macro_block_size=1)
dur = len(frames) / float(FPS)

# ----------------------------------------------------------------------------
# Optional soundtrack
# ----------------------------------------------------------------------------
if AUDIO and os.path.isfile(AUDIO):
    print("[i] adding music…")
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        tmp = OUT + ".audio.mp4"
        afilters = [f"volume={max(0.0, min(VOLUME, 100.0)) / 100.0:.3f}"]
        if FADE:
            fd = min(5.0, dur / 2.0)
            afilters.append(f"afade=t=in:st=0:d={fd:.2f}")
            afilters.append(f"afade=t=out:st={max(dur - fd, 0.0):.2f}:d={fd:.2f}")
        cmd = [ff, "-y", "-i", OUT, "-stream_loop", "-1", "-i", AUDIO,
               "-shortest", "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
               "-filter:a", ",".join(afilters), tmp]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and os.path.isfile(tmp):
            os.replace(tmp, OUT)
            print("[i] music added.")
        else:
            print("[!] could not add music — the video was saved without sound.")
            if os.path.isfile(tmp):
                os.remove(tmp)
    except Exception as _e:
        print(f"[!] could not add music ({_e}) — the video was saved without sound.")
elif AUDIO:
    print(f"[!] music file not found ({AUDIO}) — the video was saved without sound.")

try:
    with open(SIDECAR, "a", encoding="utf-8") as _f:
        _f.write(f"completed  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
                 f"— {len(frames)} frames, {dur:.1f} s\n")
except Exception:
    pass
print(f"[✓] wrote {len(frames)} frames ({dur:.1f} seconds) -> {OUT}")
if STOP["requested"]:
    print(f"[!] STOPPED_SAVED {OUT}")
