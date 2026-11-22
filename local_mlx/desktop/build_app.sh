#!/usr/bin/env bash
# Build "SLM Bistro.app": the Swift shell (SLMBistro.swift), the Bistro sources, a pinned requirements file and uv.
# Uses an existing compatible Python runtime. Launch never downloads another environment automatically.
#
#   local_mlx/desktop/build_app.sh                      # build/SLM Bistro.app, ad-hoc signed (runs on this Mac)
#   local_mlx/desktop/build_app.sh --python PATH        # use an existing env instead of installing one
#   local_mlx/desktop/build_app.sh --live               # run the repo's sources in place (development)
#   local_mlx/desktop/build_app.sh --layers local_mlx/packaging/_export  # bundle verified shared Python layers
#   local_mlx/desktop/build_app.sh --sign "Developer ID Application: NAME (TEAMID)" \
#                                  --notarize PROFILE --dmg  # a release others can open
#   (PROFILE: once, `xcrun notarytool store-credentials PROFILE --apple-id … --team-id … --password <app password>`)
#
# Options: --out DIR (default local_mlx/desktop/build) · --uv PATH (default: `command -v uv`) · --bundle-id ID
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$HERE/build"; PYTHON=""; LIVE=0; SIGN=""; NOTARIZE=""; DMG=0; LAYERS=""; UV="$(command -v uv || true)"
BUNDLE_ID="${BUNDLE_ID:-com.slmbistro.desktop}"
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift ;;
    --python) PYTHON="$2"; shift ;;
    --live) LIVE=1 ;;
    --layers) LAYERS="$2"; shift ;;
    --sign) SIGN="$2"; shift ;;
    --notarize) NOTARIZE="$2"; shift ;;
    --dmg) DMG=1 ;;
    --uv) UV="$2"; shift ;;
    --bundle-id) BUNDLE_ID="$2"; shift ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ -z "$LAYERS" ] || [ -f "$LAYERS/app-native/pyvenv.cfg" ] || { echo "--layers needs a verified venvstacks export"; exit 2; }
# the app starts with / as its working directory: store an absolute path (the venv's own link, not its target)
if [ -n "$PYTHON" ]; then
  [ -x "$PYTHON" ] || { echo "[build] --python $PYTHON is not an executable"; exit 2; }
  PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")"
fi
if [ -n "$LAYERS" ]; then
  LAYER_KIB="$(du -sk "$LAYERS" | awk '{print $1}')"
  echo "[build] Layer payload: $LAYER_KIB KiB allocated (additional to the shell/source payload)."
elif [ -z "$PYTHON" ]; then
  PYTHON="$REPO/local_mlx/.venv/bin/python"
  [ -x "$PYTHON" ] || { echo "[build] Select an existing compatible runtime with --python PATH. No automatic environment installation."; exit 2; }
fi
[ -n "$NOTARIZE" ] && [ -z "$SIGN" ] && { echo "--notarize needs --sign (a Developer ID Application identity)"; exit 2; }

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$REPO/pyproject.toml")"
MIN_MACOS="14.0"
[ -z "$LAYERS" ] || MIN_MACOS="26.0"   # the pinned mlx-metal 0.32.4 wheel targets macOS 26
APP="$OUT/SLM Bistro.app"
C="$APP/Contents"
echo "[build] SLM Bistro $VERSION → $APP"
rm -rf "$APP"
mkdir -p "$C/MacOS" "$C/Resources"

# 1. the shell
swiftc -O -swift-version 5 -target arm64-apple-macos14.0 -o "$C/MacOS/SLMBistro" "$HERE/SLMBistro.swift"

# 2. Info.plist
cat > "$C/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>SLM Bistro</string>
  <key>CFBundleDisplayName</key><string>SLM Bistro</string>
  <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
  <key>CFBundleExecutable</key><string>SLMBistro</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>LSMinimumSystemVersion</key><string>$MIN_MACOS</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>NSHumanReadableCopyright</key><string>Small LM Bistro · Apache-2.0</string>
  <key>NSRemovableVolumesUsageDescription</key><string>SLM Bistro keeps models, datasets and outputs in the folders you choose, which can be on an external drive.</string>
  <key>NSNetworkVolumesUsageDescription</key><string>SLM Bistro keeps models, datasets and outputs in the folders you choose, which can be on a network drive.</string>
  <key>NSDocumentsFolderUsageDescription</key><string>SLM Bistro reads and writes models, datasets and outputs in the folders you choose.</string>
  <key>NSDesktopFolderUsageDescription</key><string>SLM Bistro reads and writes models, datasets and outputs in the folders you choose.</string>
  <key>NSDownloadsFolderUsageDescription</key><string>SLM Bistro saves exports and reads files you add from Downloads.</string>
</dict></plist>
PLIST

# 3. icon: the masthead sigil on a rounded square
ICON_SRC="$HERE/AppIcon.icns"
if [ ! -f "$ICON_SRC" ]; then
  T="$(mktemp -d)"
  qlmanage -t -s 1024 -o "$T" "$REPO/assets/logos/phenakistoscope.svg" >/dev/null 2>&1
  swift - "$T/phenakistoscope.svg.png" "$T/icon.png" <<'SWIFT'
import AppKit
let a = CommandLine.arguments
let src = NSImage(contentsOfFile: a[1])!
let img = NSImage(size: NSSize(width: 1024, height: 1024))
img.lockFocus()
let r = NSRect(x: 100, y: 100, width: 824, height: 824)
NSBezierPath(roundedRect: r, xRadius: 185, yRadius: 185).addClip()
src.draw(in: r)
img.unlockFocus()
let rep = NSBitmapImageRep(data: img.tiffRepresentation!)!
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: a[2]))
SWIFT
  mkdir -p "$T/AppIcon.iconset"
  for s in 16 32 128 256 512; do
    sips -z $s $s "$T/icon.png" --out "$T/AppIcon.iconset/icon_${s}x${s}.png" >/dev/null
    sips -z $((s * 2)) $((s * 2)) "$T/icon.png" --out "$T/AppIcon.iconset/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$T/AppIcon.iconset" -o "$ICON_SRC"
  rm -rf "$T"
fi
cp "$ICON_SRC" "$C/Resources/AppIcon.icns"

# 4. sources, requirements, uv, launcher defaults
cp "$REPO/local_mlx/requirements-local.txt" "$C/Resources/requirements.txt"
if [ "$LIVE" = 1 ]; then
  SOURCE="$REPO"
else
  mkdir -p "$C/Resources/app"
  rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '._*' --exclude '.DS_Store' \
    "$REPO/bistro" "$REPO/assets" "$REPO/local_mlx/bistro_local" "$C/Resources/app/"
  mkdir -p "$C/Resources/app/bistro_local/layer_resources"
  for resource in "$REPO/local_mlx/packaging/"*.py "$REPO/local_mlx/packaging/venvstacks.toml"; do
    cp "$resource" "$C/Resources/app/bistro_local/layer_resources/"
  done
  SOURCE=""
fi
if [ -n "$LAYERS" ]; then
  # APFS clones share physical extents and remain independent on writes. Other filesystems use an ordinary copy.
  if ! /bin/cp -cR "$LAYERS" "$C/Resources/layers"; then
    rm -r "$C/Resources/layers"
    /bin/cp -R "$LAYERS" "$C/Resources/layers"
  fi
  # Launchers derive paths from relative metadata with Python -S. Remove generated absolute-path startup files
  # before signing, and never rewrite signed resources on the target Mac.
  python3 - "$C/Resources/layers" <<'PY'
from pathlib import Path
import shutil, sys
root = Path(sys.argv[1])
for cache in root.rglob('__pycache__'):
    if cache.is_dir() and not cache.is_symlink():
        shutil.rmtree(cache)
for layer in root.iterdir():
    if not layer.is_dir():
        continue
    for startup in layer.glob('lib/python*/site-packages/sitecustomize.py'):
        startup.unlink()
# Gradio 5 otherwise creates this beside its installed code on first import, invalidating the resource seal.
import uuid
for package in root.glob('app-ui/lib/python*/site-packages/gradio'):
    (package / 'hash_seed.txt').write_text(uuid.uuid4().hex)
PY
  if [ -x "$C/Resources/layers/app-ui/bin/python" ]; then
    mkdir -p "$C/Resources/bin"
    cat > "$C/Resources/bin/slm-bistro" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
BISTRO_RESOURCES="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONHOME PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
export BISTRO_UV="${BISTRO_UV:-$BISTRO_RESOURCES/uv}"
exec "$BISTRO_RESOURCES/layers/cpython-3.12/bin/python" -B -P \
  "$BISTRO_RESOURCES/app/bistro_local/layer_environment.py" \
  --layer "$BISTRO_RESOURCES/layers/app-ui" -- "$@"
SH
    chmod +x "$C/Resources/bin/slm-bistro"
  fi
fi
if [ -n "$UV" ] && [ -x "$UV" ]; then
  cp "$UV" "$C/Resources/uv"
else
  echo "[build] ⚠ no uv found: the app needs --python, or uv installed on the target Mac, for its first start"
fi
python3 - "$C/Resources/launcher.json" "$PYTHON" "$SOURCE" <<'PY'
import json, sys
out, py, src = sys.argv[1:]
json.dump({k: v for k, v in (("python", py), ("source", src)) if v}, open(out, "w"), indent=2)
PY

# 5. signing: ad-hoc for this Mac, or Developer ID with the hardened runtime for a release
find "$APP" -name '._*' -delete
if [ -n "$SIGN" ]; then
  [ -f "$C/Resources/uv" ] && codesign --force --options runtime --timestamp -s "$SIGN" "$C/Resources/uv"
  codesign --force --options runtime --timestamp -s "$SIGN" "$APP"
else
  [ -f "$C/Resources/uv" ] && codesign --force -s - "$C/Resources/uv"
  codesign --force -s - "$APP"
fi
codesign --verify --strict "$APP" && echo "[build] signature ok ($([ -n "$SIGN" ] && echo "$SIGN" || echo ad-hoc))"

# 6. notarization and disk image
if [ -n "$NOTARIZE" ]; then
  ditto -c -k --keepParent "$APP" "$OUT/SLM Bistro.zip"
  xcrun notarytool submit "$OUT/SLM Bistro.zip" --keychain-profile "$NOTARIZE" --wait
  xcrun stapler staple "$APP"
  rm -f "$OUT/SLM Bistro.zip"
fi
if [ "$DMG" = 1 ]; then
  T="$(mktemp -d)"
  cp -R "$APP" "$T/"
  ln -s /Applications "$T/Applications"
  hdiutil create -volname "SLM Bistro" -srcfolder "$T" -ov -format UDZO "$OUT/SLM-Bistro-$VERSION.dmg" >/dev/null
  rm -rf "$T"
  [ -n "$SIGN" ] && codesign --force -s "$SIGN" "$OUT/SLM-Bistro-$VERSION.dmg"
  [ -n "$NOTARIZE" ] && xcrun notarytool submit "$OUT/SLM-Bistro-$VERSION.dmg" --keychain-profile "$NOTARIZE" --wait \
    && xcrun stapler staple "$OUT/SLM-Bistro-$VERSION.dmg"
  echo "[build] disk image: $OUT/SLM-Bistro-$VERSION.dmg"
fi
du -sh "$APP" | sed 's/^/[build] size /'
