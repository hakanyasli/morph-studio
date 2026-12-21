#!/bin/bash
# Morph Studio.command — one-click, self-installing launcher.
#
# Give your kids a folder containing:
#     Morph Studio.command   (this file)
#     morph_gui.py
#     latent_morph.py
#
# First double-click: asks permission, installs everything it needs into a
# private ./venv inside this folder (nothing touches the rest of the Mac),
# then launches the GUI. Every later double-click: launches instantly.
#
# Works on Apple Silicon (M1/M2) and Intel Macs. Needs internet on first run
# (Python packages ~2 GB + the AI model ~2.6 GB downloads on first Generate).

set -u
cd "$(dirname "$0")" || exit 1

VENV="./venv"
PY="$VENV/bin/python3"
PKGS=(torch "diffusers>=0.27" transformers accelerate imageio imageio-ffmpeg pillow numpy)

pause_exit() { echo; read -r -p "Press Return to close… "; exit "${1:-1}"; }

echo "=============================================="
echo "   Morph Studio — painting → painting morphs"
echo "=============================================="
echo

# ---- 1. files present? -----------------------------------------------------
for f in morph_gui.py latent_morph.py model_fetch.py; do
  if [ ! -f "$f" ]; then
    echo "ERROR: $f is missing from this folder."
    echo "Keep this launcher together with morph_gui.py, latent_morph.py and model_fetch.py."
    pause_exit 1
  fi
done

# ---- 2. python3 available? -------------------------------------------------
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required but not found on this Mac."
  echo
  read -r -p "Install Apple's Command Line Tools now (includes Python 3)? [y/n] " ans
  if [ "$ans" = "y" ] || [ "$ans" = "Y" ]; then
    xcode-select --install
    echo
    echo "A system dialog has opened — finish that installation,"
    echo "then double-click this file again."
  else
    echo "Cannot continue without Python 3."
  fi
  pause_exit 1
fi
echo "[ok] Python 3 found: $(command -v python3)"

# ---- 3. private venv present? ---------------------------------------------
if [ ! -x "$PY" ]; then
  echo
  echo "First-time setup needed. This will:"
  echo "  • create a private 'venv' folder HERE (nothing system-wide)"
  echo "  • download ~2 GB of Python packages: ${PKGS[*]}"
  echo
  read -r -p "Proceed with installation? [y/n] " ans
  if [ "$ans" != "y" ] && [ "$ans" != "Y" ]; then
    echo "Setup cancelled."
    pause_exit 0
  fi
  echo
  echo "[..] creating virtual environment…"
  python3 -m venv "$VENV" || { echo "ERROR: could not create venv."; pause_exit 1; }
  echo "[..] installing packages (this takes a few minutes)…"
  "$PY" -m pip install --upgrade pip || { echo "ERROR: pip upgrade failed."; pause_exit 1; }
  "$PY" -m pip install "${PKGS[@]}" || {
    echo "ERROR: package installation failed. Check the internet connection"
    echo "and double-click this file to retry — it resumes where it left off."
    pause_exit 1
  }
  echo "[ok] installation complete."
fi

# ---- 4. sanity-check the env, then launch ----------------------------------
if ! "$PY" -c "import torch, diffusers, imageio, PIL, numpy" >/dev/null 2>&1; then
  echo "[!] The venv exists but packages look incomplete — reinstalling…"
  "$PY" -m pip install "${PKGS[@]}" || { echo "ERROR: reinstall failed."; pause_exit 1; }
fi

echo "[ok] launching Morph Studio…"
echo "     (first Generate downloads the ~2.6 GB AI model once, then it's cached)"
exec "$PY" morph_gui.py
