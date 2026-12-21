#!/bin/bash
# Build "Morph Studio.app" and a drag-to-Applications DMG.
#   usage:  packaging/build_app.sh [version]
# Output:   dist/Morph Studio.app   and   dist/MorphStudio-<version>-arm64.dmg
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VERSION="${1:-2.0.0}"
PY="${PYTHON:-$ROOT/venv/bin/python3}"
export MORPH_VERSION="$VERSION"

[ "$(uname -m)" = "arm64" ] || { echo "Build on an Apple Silicon Mac."; exit 1; }

echo "== icon"
"$PY" packaging/make_icon.py

echo "== app (PyInstaller)"
"$PY" -m PyInstaller --noconfirm --clean \
      --distpath "$ROOT/dist" --workpath "$ROOT/build" \
      packaging/morph_studio.spec

APP="$ROOT/dist/Morph Studio.app"
[ -d "$APP" ] || { echo "build failed: no app"; exit 1; }

# ad-hoc signature: required on Apple Silicon; NOT a Developer ID signature
codesign --force --deep --sign - "$APP"

echo "== dmg"
DMG="$ROOT/dist/MorphStudio-$VERSION-arm64.dmg"
STAGE="$(mktemp -d)"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
cp "$ROOT/packaging/FIRST_OPEN.txt" "$STAGE/Read me first.txt" 2>/dev/null || true
rm -f "$DMG"
hdiutil create -volname "Morph Studio" -srcfolder "$STAGE" \
        -fs HFS+ -format ULMO -ov "$DMG"
rm -rf "$STAGE"

du -sh "$APP" "$DMG"
echo "done -> $DMG"
