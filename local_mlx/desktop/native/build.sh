#!/usr/bin/env bash
set -euo pipefail
BISTRO_NATIVE_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BISTRO_NATIVE_REPO="$(cd "$BISTRO_NATIVE_HERE/../../.." && pwd)"
BISTRO_NATIVE_OUT="${BISTRO_NATIVE_OUT:-$BISTRO_NATIVE_HERE/build}"
BISTRO_NATIVE_PYTHON="${BISTRO_PYTHON:-$BISTRO_NATIVE_REPO/local_mlx/.venv/bin/python}"
BISTRO_NATIVE_APP="$BISTRO_NATIVE_OUT/SLM Bistro Native.app"
mkdir -p "$BISTRO_NATIVE_APP/Contents/MacOS" "$BISTRO_NATIVE_APP/Contents/Resources/fonts"
"$BISTRO_NATIVE_PYTHON" "$BISTRO_NATIVE_HERE/export_ui.py" "$BISTRO_NATIVE_APP/Contents/Resources/interface.json"
"$BISTRO_NATIVE_PYTHON" "$BISTRO_NATIVE_HERE/export_graphics.py" "$BISTRO_NATIVE_APP/Contents/Resources/interface.json" "$BISTRO_NATIVE_APP/Contents/Resources/graphics"
swiftc -parse-as-library -O -swift-version 5 -target arm64-apple-macos14.0 -o "$BISTRO_NATIVE_APP/Contents/MacOS/BistroNative" "$BISTRO_NATIVE_HERE/NativeBistro.swift" "$BISTRO_NATIVE_HERE/NativeMap.swift" "$BISTRO_NATIVE_HERE/NativeActivity.swift" "$BISTRO_NATIVE_HERE/NativeControls.swift" "$BISTRO_NATIVE_HERE/NativeMonitor.swift"
"$BISTRO_NATIVE_PYTHON" - "$BISTRO_NATIVE_APP/Contents/Resources/launcher.json" "$BISTRO_NATIVE_PYTHON" "$BISTRO_NATIVE_REPO" <<'PY'
import sys,json
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'python':sys.argv[2],'source':sys.argv[3]}))
PY
find "$BISTRO_NATIVE_APP/Contents/Resources/fonts" -maxdepth 1 -type f -delete
cp "$BISTRO_NATIVE_HERE/fonts/"*.ttf "$BISTRO_NATIVE_APP/Contents/Resources/fonts/"
cp "$BISTRO_NATIVE_REPO/assets/fonts/IBMPlexMono-Regular.ttf" "$BISTRO_NATIVE_REPO/assets/fonts/BebasNeue-Regular.ttf" "$BISTRO_NATIVE_REPO/fonts/fradle_b.ttf" "$BISTRO_NATIVE_APP/Contents/Resources/fonts/"
cp "$BISTRO_NATIVE_REPO/local_mlx/desktop/AppIcon.icns" "$BISTRO_NATIVE_APP/Contents/Resources/"
cat > "$BISTRO_NATIVE_APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>SLM Bistro Native</string>
<key>CFBundleIdentifier</key><string>com.slmbistro.native</string>
<key>CFBundleExecutable</key><string>BistroNative</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>2.1.0</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
codesign --force -s - "$BISTRO_NATIVE_APP"
codesign --verify --strict "$BISTRO_NATIVE_APP"
printf '%s\n' "$BISTRO_NATIVE_APP"
