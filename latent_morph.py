#!/usr/bin/env python3
"""
latent_morph.py — latent-space morph between two paintings (Morph Studio engine).

Encodes both images into Stable Diffusion's latent space, spherically
interpolates (slerp) between them frame-by-frame, and re-denoises each
interpolated latent so the model *paints* the in-between imagery instead of
just cross-fading. Outputs an .mp4.

v2 additions
  • SD-Turbo "fast" mode: 1–4 denoise steps, no guidance pass, continuous
    noise levels (no frame-to-frame jumps from step rounding).
  • Attention blending (inspired by FreeMorph, ICCV 2025): while an in-between
    frame is painted, every self-attention layer also looks at painting A and
    painting B — weighted by how far along the morph we are. The frame borrows
    real textures and shapes from both originals, so transitions stay
    coherent instead of drifting into generic imagery.

CONFIG via environment variables (all optional except the two image paths):
    MORPH_IMG_A / MORPH_IMG_B   absolute paths to the two paintings (required)
    MORPH_OUT       output .mp4               (default: ~/Movies/latent_morph.mp4)
    MORPH_MODEL     "turbo" | "classic" | any HF id   (default: turbo)
    MORPH_PROMPT_A / MORPH_PROMPT_B / MORPH_NEG   text steering
    MORPH_FRAMES    morph frames              (default: 24)
    MORPH_STEPS     denoise steps per frame   (default: turbo 2, classic 20)
    MORPH_STRENGTH  0 = faithful .. 1 = wild  (default: 0.6)
    MORPH_GUIDANCE  guidance (classic only)   (default: 7.5)
    MORPH_BLEND     attention blending 0..1   (default: 0.8, 0 = off)
    MORPH_REFINE    extra frames at big jumps, as a share of FRAMES (default: 0.34)
    MORPH_SIZE      longest edge in px        (default: 512)
    MORPH_FPS, MORPH_SEED, MORPH_INTERP, MORPH_RAMP, MORPH_PINGPONG,
    MORPH_PREVIEW, MORPH_AUDIO, MORPH_VOLUME, MORPH_FADE, MORPH_DTYPE
"""

import os
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import sys
import math
import gc
import time
import signal
import subprocess
import warnings
import functools
from datetime import datetime

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import imageio.v2 as imageio
from diffusers import (StableDiffusionImg2ImgPipeline,
                       DPMSolverMultistepScheduler, EulerDiscreteScheduler)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_fetch

print = functools.partial(print, flush=True)   # every message reaches the GUI live


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
IMG_A    = os.getenv("MORPH_IMG_A")
IMG_B    = os.getenv("MORPH_IMG_B")
OUT      = os.getenv("MORPH_OUT", os.path.expanduser("~/Movies/latent_morph.mp4"))
MODEL_IN = os.getenv("MORPH_MODEL", model_fetch.DEFAULT_KEY)
MINFO    = model_fetch.resolve(MODEL_IN)
MODEL    = MINFO["id"]
TURBO    = "turbo" in MODEL.lower()
PROMPT_A = os.getenv("MORPH_PROMPT_A", "abstract painting, flowing organic forms, rich luminous texture")
PROMPT_B = os.getenv("MORPH_PROMPT_B", "abstract painting, flowing organic forms, rich luminous texture")
NEG      = os.getenv("MORPH_NEG", "low quality, blurry, jpeg artifacts, watermark, text, frame, border")
FRAMES   = int(os.getenv("MORPH_FRAMES", "24"))
STEPS    = int(os.getenv("MORPH_STEPS", "2" if TURBO else "20"))
if TURBO:
    STEPS = max(1, min(STEPS, 4))        # turbo is trained for 1–4 steps
STRENGTH = float(os.getenv("MORPH_STRENGTH", "0.6"))
GUIDANCE = float(os.getenv("MORPH_GUIDANCE", "7.5"))
BLEND    = max(0.0, min(float(os.getenv("MORPH_BLEND", "0.8")), 1.0))
SIZE     = int(os.getenv("MORPH_SIZE", "512"))
FPS      = int(os.getenv("MORPH_FPS", "12"))
SEED     = int(os.getenv("MORPH_SEED", "42"))
INTERP   = int(os.getenv("MORPH_INTERP", "1"))
PREVIEW  = os.getenv("MORPH_PREVIEW", "")
AUDIO    = os.getenv("MORPH_AUDIO", "")
VOLUME   = float(os.getenv("MORPH_VOLUME", "70"))
FADE     = os.getenv("MORPH_FADE", "1") == "1"
PINGPONG = os.getenv("MORPH_PINGPONG", "0") == "1"
RAMP     = os.getenv("MORPH_RAMP", "1") == "1"
USE_CFG  = (not TURBO) and GUIDANCE > 1.0

if not IMG_A or not IMG_B:
    sys.exit("ERROR: set MORPH_IMG_A and MORPH_IMG_B to absolute image paths.")
for p in (IMG_A, IMG_B):
    if not os.path.isfile(p):
        sys.exit(f"ERROR: file not found: {p}")

if os.path.exists(OUT):                  # never overwrite an existing video
    _root, _ext = os.path.splitext(OUT)
    OUT = f"{_root}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{_ext or '.mp4'}"

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

# float32 is the SAFE default on MPS — float16 often produces NaN (black frames).
DTYPE_NAME = os.getenv("MORPH_DTYPE", "float32")
DTYPE = torch.float16 if DTYPE_NAME == "float16" else torch.float32

_out_n = ((FRAMES - 1) * INTERP + 1) if (INTERP > 1 and FRAMES > 1) else FRAMES
if PINGPONG and _out_n > 2:
    _out_n = _out_n * 2 - 2

print(f"[i] device={DEVICE} dtype={DTYPE} model={MODEL}")
print("[i] ---------------- run configuration ----------------")
print(f"[i]   input  A : {IMG_A}")
print(f"[i]   input  B : {IMG_B}")
print(f"[i]   output   : {OUT}")
print(f"[i]   prompt A : {PROMPT_A}")
print(f"[i]   prompt B : {PROMPT_B}")
print(f"[i]   mode={'turbo' if TURBO else 'classic'}  strength={STRENGTH}  "
      f"guidance={GUIDANCE if USE_CFG else 'off'}  blend={BLEND}  ramp={'on' if RAMP else 'off'}")
print(f"[i]   frames={FRAMES}  steps={STEPS}  smoothing={INTERP}x  "
      f"size={SIZE}px  fps={FPS}  seed={SEED}  pingpong={PINGPONG}")
print(f"[i]   projected: {_out_n} output frames = {_out_n / float(FPS):.1f} seconds")
print("[i] ---------------------------------------------------")

SIDECAR = os.path.splitext(OUT)[0] + ".txt"
try:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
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
            f"mode       : {'turbo' if TURBO else 'classic'}\n"
            f"strength   : {STRENGTH}\n"
            f"guidance   : {GUIDANCE if USE_CFG else 'off'}\n"
            f"blend      : {BLEND}\n"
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


def free_memory():
    gc.collect()
    if DEVICE == "mps":
        torch.mps.empty_cache()
    elif DEVICE == "cuda":
        torch.cuda.empty_cache()


# Graceful stop: the GUI sends SIGTERM; finish the current frame, then save.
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
    """Common canvas: aspect of the more extreme image, longest edge =
    `longest` px, both dims multiples of 8."""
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
    return max(int(round(w / 8)) * 8, 64), max(int(round(h / 8)) * 8, 64)


def load_fit(path, tw, th):
    """Fit inside tw×th (no crop), black letterbox, [-1,1] tensor (1,3,H,W)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(tw / w, th / h)
    nw, nh = max(int(round(w * s)), 1), max(int(round(h * s)), 1)
    img = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (0, 0, 0))
    canvas.paste(img, ((tw - nw) // 2, (th - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(DEVICE, DTYPE)


def slerp(t, v0, v1, dot_threshold=0.9995):
    v0f, v1f = v0.flatten().float(), v1.flatten().float()
    dot = torch.sum(v0f * v1f) / (v0f.norm() * v1f.norm() + 1e-8)
    if torch.abs(dot) > dot_threshold:
        return (1.0 - t) * v0 + t * v1
    theta0 = torch.acos(torch.clamp(dot, -1.0, 1.0))
    sin0 = torch.sin(theta0)
    return (torch.sin((1.0 - t) * theta0) / sin0) * v0 + (torch.sin(t * theta0) / sin0) * v1


def encode_image(vae, img_tensor, generator):
    with torch.no_grad():
        lat = vae.encode(img_tensor).latent_dist.sample(generator=generator)
    return lat * vae.config.scaling_factor


def encode_text(pipe, txt):
    tok, te = pipe.tokenizer, pipe.text_encoder
    ids = tok(txt, padding="max_length", max_length=tok.model_max_length,
              truncation=True, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        return te(ids)[0]


# ----------------------------------------------------------------------------
# Attention blending (FreeMorph-style)
# ----------------------------------------------------------------------------
# The UNet batch is [frame row(s) | painting A | painting B].
# In every self-attention layer the frame's queries attend to its own keys AND
# to the keys/values of A and B, with log-weights (1-alpha)*w and alpha*w.
# A and B themselves attend normally, so they just provide clean references.
BLEND_STATE = {"on": False, "alpha": 0.0, "w": BLEND, "nf": 1}
_ATTN_BYTES = 400 * 1024 * 1024          # cap per attention chunk (memory safety)


def _sdpa(q, k, v, bias=None):
    rows = int(_ATTN_BYTES // max(1, q.shape[0] * q.shape[1] * k.shape[2] * 4))
    rows = max(64, rows)
    if rows >= q.shape[2]:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    return torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + rows], k, v, attn_mask=bias)
                      for i in range(0, q.shape[2], rows)], dim=2)


class MorphAttnProcessor:
    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, *args, **kwargs):
        residual = hidden_states
        ndim = hidden_states.ndim
        if ndim == 4:
            b0, c0, h0, w0 = hidden_states.shape
            hidden_states = hidden_states.view(b0, c0, h0 * w0).transpose(1, 2)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        is_self = encoder_hidden_states is None
        ctx = hidden_states if is_self else encoder_hidden_states
        if not is_self and attn.norm_cross:
            ctx = attn.norm_encoder_hidden_states(ctx)

        q, k, v = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        B, L, _ = q.shape
        H = attn.heads
        D = q.shape[-1] // H

        def split(x):
            return x.view(x.shape[0], -1, H, D).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)

        st = BLEND_STATE
        n = st["nf"]                       # frame rows (2 with guidance: uncond+cond)
        if is_self and st["on"] and B == n + 2:
            a, w = st["alpha"], st["w"]
            # batch = [frame rows…, A, B]; every frame row sees A's and B's tokens
            kA, kB = k[n:n + 1].expand(n, -1, -1, -1), k[n + 1:].expand(n, -1, -1, -1)
            vA, vB = v[n:n + 1].expand(n, -1, -1, -1), v[n + 1:].expand(n, -1, -1, -1)
            K = torch.cat([k[:n], kA, kB], dim=2)
            V = torch.cat([v[:n], vA, vB], dim=2)
            bias = torch.zeros(1, 1, 1, 3 * L, device=q.device, dtype=q.dtype)
            # own tokens lose weight as blending rises, so the originals win
            bias[..., :L] = math.log(max(1.0 - 0.75 * w, 1e-6))
            bias[..., L:2 * L] = math.log(max(w * (1.0 - a), 1e-6))
            bias[..., 2 * L:] = math.log(max(w * a, 1e-6))
            out = torch.cat([_sdpa(q[:n], K, V, bias), _sdpa(q[n:], k[n:], v[n:])], dim=0)
        else:
            out = _sdpa(q, k, v)

        out = out.transpose(1, 2).reshape(B, -1, H * D).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        if ndim == 4:
            out = out.transpose(-1, -2).reshape(b0, c0, h0, w0)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


# ----------------------------------------------------------------------------
# Load model (we borrow the pipeline's parts for a custom denoise loop)
# ----------------------------------------------------------------------------
try:
    MODEL_PATH, _variant = model_fetch.ensure(MODEL_IN, log=print)
except Exception as _e:
    print(f"[!] {_e}")
    sys.exit(2)

_kw = {"variant": _variant} if _variant else {}
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL_PATH, torch_dtype=DTYPE, safety_checker=None,
    requires_safety_checker=False, feature_extractor=None, **_kw)
if TURBO:
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing")
else:
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(DEVICE)
pipe.vae.enable_slicing()

vae, unet, scheduler = pipe.vae, pipe.unet, pipe.scheduler
unet.set_attn_processor(MorphAttnProcessor())
print("[i] model ready — encoding your two paintings into latent space…")

gen = torch.Generator(device="cpu").manual_seed(SEED)    # portable across backends
TW, TH = _target_dims(IMG_A, IMG_B, SIZE)
print(f"[i] canvas: {TW}x{TH} (longest edge {SIZE}px, aspect preserved, black letterbox)")
lat_a = encode_image(vae, load_fit(IMG_A, TW, TH), gen)
lat_b = encode_image(vae, load_fit(IMG_B, TW, TH), gen)

emb_a = encode_text(pipe, PROMPT_A)
emb_b = encode_text(pipe, PROMPT_B)
neg_emb = encode_text(pipe, NEG) if USE_CFG else None
pipe.text_encoder = pipe.text_encoder.to("cpu")        # no longer needed
free_memory()

# One fixed noise tensor shared by every frame -> smooth, coherent motion
noise = torch.randn(lat_a.shape, generator=gen, device="cpu").to(DEVICE, DTYPE)


def frame_timesteps(strength):
    """Return the descending timesteps to denoise through, or [] for none."""
    if TURBO:
        t0 = int(round(999 * strength))
        if t0 < 1:
            return []
        ts = sorted({max(1, int(round(x))) for x in
                     np.linspace(t0, 0, STEPS, endpoint=False)}, reverse=True)
        scheduler.set_timesteps(timesteps=ts, device=DEVICE)
        return scheduler.timesteps
    scheduler.set_timesteps(STEPS, device=DEVICE)
    n = min(int(round(STEPS * strength)), STEPS)
    if n <= 0:
        return []
    return scheduler.timesteps[max(STEPS - n, 0):]


def paint(init_lat, text_emb, alpha, timesteps):
    """Denoise one frame. With blending on, A and B ride along in the batch."""
    refs = BLEND > 0.0 and 0.0 < alpha < 1.0
    nf = 2 if USE_CFG else 1               # frame rows in the UNet batch
    BLEND_STATE.update(on=refs, alpha=alpha, w=BLEND, nf=nf)
    # latents: [frame, A, B]; UNet batch: [frame(uncond), frame, A, B] —
    # the references only need their conditioned pass, never guidance
    x = torch.cat([init_lat, lat_a, lat_b]) if refs else init_lat
    embs = ([neg_emb] if USE_CFG else []) + [text_emb] + ([emb_a, emb_b] if refs else [])
    cond = torch.cat(embs)
    m = x.shape[0]
    lat = scheduler.add_noise(x, noise.repeat(m, 1, 1, 1), timesteps[:1])
    for t in timesteps:
        model_in = torch.cat([lat[:1], lat]) if USE_CFG else lat
        model_in = scheduler.scale_model_input(model_in, t)
        with torch.no_grad():
            pred = unet(model_in, t, encoder_hidden_states=cond).sample
        if USE_CFG:
            frame = pred[:1] + GUIDANCE * (pred[1:2] - pred[:1])
            pred = torch.cat([frame, pred[2:]])
        lat = scheduler.step(pred, t, lat).prev_sample
    BLEND_STATE["on"] = False
    return lat[:1]


# ----------------------------------------------------------------------------
# Render frames
# ----------------------------------------------------------------------------
# Pass 1 paints FRAMES evenly spaced frames. Pass 2 ("refine", idea from
# IMPUS / FreeMorph: perceptually uniform morphs) paints EXTRA frames exactly
# where the picture jumps the most, so no single step is abrupt.
REFINE = max(0.0, float(os.getenv("MORPH_REFINE", "0.34")))
N_EXTRA = int(round(FRAMES * REFINE)) if FRAMES >= 3 else 0
TOTAL = FRAMES + N_EXTRA


def render(a):
    """Paint the frame at morph position a (0..1); return (uint8 HxWx3, strength)."""
    init_lat = slerp(a, lat_a, lat_b)
    text_emb = (1.0 - a) * emb_a + a * emb_b
    frame_strength = STRENGTH * math.sin(math.pi * a) if RAMP else STRENGTH

    ts = frame_timesteps(frame_strength)
    lat = paint(init_lat, text_emb, a, ts) if len(ts) else init_lat

    if torch.isnan(lat).any():
        print("[!] NaN detected — frames will be black (float16-on-MPS). "
              "Re-run with MORPH_DTYPE=float32.")
    with torch.no_grad():
        img = vae.decode(lat / vae.config.scaling_factor).sample
    img = ((img.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    img = img[0].permute(1, 2, 0).cpu().numpy()
    if PREVIEW:
        try:
            Image.fromarray(img).save(PREVIEW + ".tmp.png")
            os.replace(PREVIEW + ".tmp.png", PREVIEW)
        except Exception:
            pass
    del lat, init_lat, text_emb
    free_memory()
    return img, frame_strength


def change(f0, f1):
    """Cheap perceptual distance: mean abs difference of 64-px thumbnails."""
    s0 = np.asarray(Image.fromarray(f0).resize((64, 64), Image.BILINEAR), np.float32)
    s1 = np.asarray(Image.fromarray(f1).resize((64, 64), Image.BILINEAR), np.float32)
    return float(np.abs(s0 - s1).mean()) + 1e-3


print(f"[i] rendering {TOTAL} frames…")
painted = []                                        # (alpha, image), kept sorted
t_start = time.time()


def report(a, st):
    n = len(painted)
    el = time.time() - t_start
    eta = el / n * (TOTAL - n)
    print(f"[+] frame {n}/{TOTAL}  (alpha={a:.3f}, strength={st:.2f}, "
          f"{el / n:.1f}s/frame, ~{eta:.0f}s left)")


for i in range(FRAMES):
    a = i / max(FRAMES - 1, 1)                      # 0 .. 1
    img, st = render(a)
    painted.append((a, img))
    report(a, st)
    if STOP["requested"]:
        break

if N_EXTRA and not STOP["requested"]:
    print(f"[i] refining: {N_EXTRA} extra frames where the motion jumps most…")
    for _ in range(N_EXTRA):
        gaps = [(change(painted[j][1], painted[j + 1][1]), j)
                for j in range(len(painted) - 1)]
        _, j = max(gaps)
        a = 0.5 * (painted[j][0] + painted[j + 1][0])
        img, st = render(a)
        painted.insert(j + 1, (a, img))
        report(a, st)
        if STOP["requested"]:
            break

if STOP["requested"]:
    print(f"[!] stopped after {len(painted)} of {TOTAL} frames.")
frames = [im for _a, im in painted]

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
    # Perceptual pacing: the video keeps its planned length, but each gap gets
    # in-between frames in proportion to how much the picture changes there —
    # big changes play slowly, near-identical stretches pass quickly.
    n_gaps = len(frames) - 1
    planned = n_gaps if STOP["requested"] else FRAMES - 1
    slots = max(planned * INTERP, n_gaps)
    d = np.array([change(frames[j], frames[j + 1]) for j in range(n_gaps)])
    if os.getenv("MORPH_PACING", "1") == "1":
        share = d / d.sum() * slots
        alloc = np.maximum(1, np.floor(share)).astype(int)
        while alloc.sum() < slots:              # hand out the remainder
            alloc[np.argmax(share - alloc)] += 1
        while alloc.sum() > slots:
            cand = np.where(alloc > 1)[0]
            alloc[cand[np.argmin((share - alloc)[cand])]] -= 1
    else:
        alloc = np.full(n_gaps, max(1, slots // n_gaps))
    smooth = []
    for i in range(n_gaps):
        f0 = frames[i].astype(np.float32)
        f1 = frames[i + 1].astype(np.float32)
        steps_i = int(alloc[i])
        for k in range(steps_i):
            w = k / steps_i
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
