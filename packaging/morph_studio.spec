# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec — builds "Morph Studio.app" (Apple Silicon, embedded Python).
# Run via packaging/build_app.sh, not directly.
import os
from PyInstaller.utils.hooks import (collect_submodules, collect_data_files,
                                     copy_metadata)

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
VERSION = os.environ.get("MORPH_VERSION", "2.0.0")


def _diffusers_filter(name):
    # keep the core + Stable Diffusion pipelines only (diffusers ships 100+)
    if not name.startswith("diffusers.pipelines."):
        return True
    rest = name[len("diffusers.pipelines."):]
    return "." not in rest or rest.startswith("stable_diffusion.")


hidden = ["model_fetch", "latent_morph", "imageio.v2", "imageio_ffmpeg",
          "PIL.ImageTk", "transformers.models.clip",
          "transformers.models.clip.modeling_clip",
          "transformers.models.clip.tokenization_clip"]
hidden += collect_submodules("diffusers", filter=_diffusers_filter)

datas = [(os.path.join(ROOT, f), ".") for f in
         ("latent_morph.py", "model_fetch.py", "EceArtStart.jpg", "EceArtEnd.jpg")]
datas += collect_data_files("diffusers")
for pkg in ("diffusers", "transformers", "torch", "tokenizers", "safetensors",
            "huggingface_hub", "accelerate", "numpy", "tqdm", "regex",
            "requests", "filelock", "packaging", "pyyaml", "pillow",
            "imageio", "imageio-ffmpeg", "hf-xet"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

a = Analysis(
    [os.path.join(ROOT, "morph_gui.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    excludes=["torchvision", "torchaudio", "tensorflow", "jax", "flax",
              "matplotlib", "scipy", "pandas", "IPython", "notebook",
              "pytest", "sklearn", "cv2", "onnxruntime"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Morph Studio",
    console=False,
    target_arch="arm64",
    argv_emulation=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Morph Studio")
app = BUNDLE(
    coll,
    name="Morph Studio.app",
    icon=os.path.join(SPECPATH, "MorphStudio.icns"),
    bundle_identifier="com.hakanyasli.morphstudio",
    version=VERSION,
    info_plist={
        "CFBundleShortVersionString": VERSION,
        "CFBundleDisplayName": "Morph Studio",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "LSApplicationCategoryType": "public.app-category.graphics-design",
        "NSHumanReadableCopyright": "© 2026 Hakan YASLI",
    },
)
