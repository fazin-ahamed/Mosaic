#!/bin/bash
set -euo pipefail
app=$1
out=$2
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
icons="$work/Mosaic.iconset"
resources="$app/Contents/Resources"
mkdir -p "$icons" "$resources"
cp "$(dirname "$app")/DEPENDENCIES.txt" "$(dirname "$app")/LUCIDE-LICENSE" "$resources/"
for n in 16 32 128 256 512; do
    for scale in 1 2; do
        size=$((n * scale))
        suffix=
        if [ "$scale" = 2 ]; then suffix=@2x; fi
        sips -z "$size" "$size" studio/assets/mosaic-studio.png --out "$icons/icon_${n}x${n}$suffix.png" >/dev/null
    done
done
iconutil -c icns "$icons" -o "$resources/Mosaic.icns"
plutil -insert CFBundleIconFile -string Mosaic.icns "$app/Contents/Info.plist"
plutil -lint "$app/Contents/Info.plist"
# Keep resources out of the executable directory. Preserve Studio's relative worker lookup.
mv "$app/Contents/MacOS/runtime" "$resources/"
ln -s ../Resources/runtime "$app/Contents/MacOS/runtime"
worker="$resources/runtime/macos/build-unified-metal/bin/llama-server"
for binary in "$worker" "$app/Contents/MacOS/mosaic-studio"; do
    lipo "$binary" -verify_arch arm64
done
# Ad hoc signing provides local integrity only. No publisher identity or notarization.
codesign --force --sign - --timestamp=none "$worker"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict --verbose=2 "$app"
mkdir "$work/image"
ditto "$app" "$work/image/Mosaic Studio.app"
ln -s /Applications "$work/image/Applications"
hdiutil create -volname "Mosaic Studio" -fs HFS+ -format UDZO -srcfolder "$work/image" "$out"
hdiutil verify "$out"
mount="$work/mount"
hdiutil attach -readonly -nobrowse -mountpoint "$mount" "$out"
trap 'hdiutil detach "$mount"; rm -rf "$work"' EXIT
test "$(readlink "$mount/Applications")" = /Applications
codesign --verify --deep --strict --verbose=2 "$mount/Mosaic Studio.app"
"$mount/Mosaic Studio.app/Contents/MacOS/runtime/macos/build-unified-metal/bin/llama-server" --version
"$mount/Mosaic Studio.app/Contents/MacOS/mosaic-studio" --check-dflash
"$mount/Mosaic Studio.app/Contents/MacOS/runtime/macos/build-unified-metal/bin/llama-server" --help >"$work/args" 2>&1
grep -q 'draft-dflash2' "$work/args"
