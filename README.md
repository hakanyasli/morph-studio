# Morph Studio

**Painting → painting morph videos, made on your Mac by AI.**
Give it two paintings; it paints every in-between frame and writes an MP4 (with optional music).

Runs fully offline after a one-time model download. Apple Silicon only.

---

## Download & install

1. Go to **[Releases](../../releases/latest)** and download `MorphStudio-<version>-arm64.dmg`.
2. Open the DMG, drag **Morph Studio** onto **Applications**.
3. **First open only:** right-click (Control-click) the app → **Open** → **Open**.
   The app is not yet signed with an Apple Developer ID, so macOS asks once.
   No *Open* button? *System Settings → Privacy & Security* → scroll down → **Open Anyway**.
4. Your first video downloads the AI model once (~2.6 GB, progress shown in the app).

| Requirement | |
|---|---|
| Mac | Apple Silicon (M1 or newer). Intel Macs are not supported (PyTorch dropped them). |
| macOS | 13 Ventura or newer |
| Memory | 16 GB recommended (8 GB works at 384–512 px) |
| Disk | ~0.7 GB app + ~2.6 GB model |

---

## How it works

1. Both paintings are encoded into Stable Diffusion's latent space (never cropped — letterboxed).
2. For each frame, the two latents are spherically interpolated (slerp) and re-painted by the model,
   so the in-between imagery is *invented*, not cross-faded. Start and end frames are your real paintings.
3. **Attention blending** *(inspired by FreeMorph, ICCV 2025)* — while a frame is painted, every
   self-attention layer also attends to painting A and painting B, weighted by morph position.
   In-between frames borrow real strokes and shapes from both originals instead of drifting into generic imagery.
4. **Refinement** *(idea from IMPUS / FreeMorph: perceptually uniform morphs)* — after the first pass, extra
   frames are painted exactly where the picture jumps most.
5. **Perceptual pacing** — smoothing frames are allocated by how much the picture changes: big changes play
   slowly, near-static stretches pass quickly. Video length stays as planned.

### Modes

| Mode | Model | Steps | Speed (M2 Pro, 512 px, blending on) |
|---|---|---|---|
| **Fast** (default) | [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) | 1–4 (2) | ~2–3 s per frame |
| Classic | [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | 15–25 (20) | ~8–20 s per frame |

Default settings (24 frames, ×4 smoothing, 12 fps) make a 7.8 s video in about **90 seconds** in Fast mode.

Every video gets a `.txt` sidecar with all settings, so any result can be reproduced exactly.

---

## Run from source

```bash
git clone https://github.com/hakanyasli/morph-studio.git
cd morph-studio
open "Morph Studio.command"     # first run creates ./venv and installs packages
```

Engine only (no GUI), all settings via environment variables — see the header of `latent_morph.py`:

```bash
MORPH_IMG_A=/abs/a.jpg MORPH_IMG_B=/abs/b.jpg MORPH_OUT=/abs/out.mp4 venv/bin/python3 latent_morph.py
```

## Build the app

```bash
venv/bin/python3 -m pip install pyinstaller
packaging/build_app.sh 2.0.0          # -> dist/Morph Studio.app + dist/MorphStudio-2.0.0-arm64.dmg
```

The build is ad-hoc signed (required on Apple Silicon) but not notarised.

---

## Files

| File | Role |
|---|---|
| `morph_gui.py` | Tkinter wizard (EN/TR, light/dark). In the .app it re-launches itself with `--engine`. |
| `latent_morph.py` | The engine. |
| `model_fetch.py` | Model download with real progress; reuses anything already on disk. |
| `Morph Studio.command` | Double-click launcher for running from source. |
| `packaging/` | Icon, PyInstaller spec, build script, first-open note. |

## Credits & licences

© 2026 Hakan YASLI. Built with Claude (Anthropic).
Model weights are downloaded from Hugging Face at first use and are governed by their own licences —
see the SD-Turbo and Stable Diffusion 1.5 model cards linked above.
