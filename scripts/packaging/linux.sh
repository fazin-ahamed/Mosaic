#!/usr/bin/env bash
# Package the exact, hash-checked staging directory from package_studio.py.
set -euo pipefail
out=$(realpath "${1:?usage: linux.sh DIST APPIMAGE_RUNTIME}")
runtime=$(realpath "${2:?pass the AppImage type2 x86_64 runtime}")
cd "$(dirname "$0")/../.."
version=$(python3 -c 'import tomllib; print(tomllib.load(open("studio/Cargo.toml","rb"))["package"]["version"])')
stem=Mosaic-Studio-$version-linux-x86_64
payload="$out/staging/$stem/Mosaic Studio"
"$payload/studio/mosaic-studio" --check-dflash
(cd "$payload/studio/runtime/linux-sm86-dist" && sha256sum --check --quiet -) < studio/msc-dist.sha256
# AppImage/type2-runtime fedfad5. Verify the runtime before making it executable.
echo "617aa77314d57c8b8e4fae9c3f0b35af7b30d5529cb69e98f64f92510ed98a46  $runtime" | sha256sum -c -
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
tree=$work/tree
mkdir -p "$tree/opt" "$tree/usr/bin"
cp -a "$payload" "$tree/opt/mosaic-studio"
ln -s ../../opt/mosaic-studio/studio/mosaic-studio "$tree/usr/bin/mosaic-studio"
install -Dm644 studio/assets/mosaic-studio.svg "$tree/usr/share/icons/hicolor/scalable/apps/mosaic-studio.svg"
desktop=$tree/usr/share/applications/mosaic-studio.desktop
mkdir -p "$(dirname "$desktop")"
cat >"$desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Mosaic Studio
Comment=Chat with local models and compare inference settings
Exec=mosaic-studio %f
Icon=mosaic-studio
StartupWMClass=mosaic-studio
Categories=Utility;
Terminal=false
EOF
desktop-file-validate "$desktop"

# Preserve hashes. Distro postprocessing would strip or rewrite private ELF files.
cat >"$work/studio.spec" <<EOF
%global __os_install_post %{nil}
%global debug_package %{nil}
Name: mosaic-studio
Version: $version
Release: 1
Summary: Native desktop app for local language models
License: LicenseRef-Mosaic
URL: https://github.com/fazin-ahamed/Mosaic
AutoReqProv: no
Requires: glibc >= 2.43, libstdc++ >= 13, libgomp, libxcb, libxkbcommon-x11, vulkan-loader, fontconfig, python3 >= 3.11, systemd
%description
Mosaic Studio runs local GGUF models. The NVIDIA worker needs an sm_86
GPU, its driver, CUDA 13 runtime and cuBLAS. See /opt/mosaic-studio/README.md.
%install
mkdir -p "%{buildroot}"
cp -a "$tree/." "%{buildroot}/"
%files
/opt/mosaic-studio
/usr/bin/mosaic-studio
/usr/share/applications/mosaic-studio.desktop
/usr/share/icons/hicolor/scalable/apps/mosaic-studio.svg
EOF
rpmbuild --quiet -bb --define "_topdir $work/rpm" --define '_binary_payload w5.zstdio' \
    --define 'source_date_epoch_from_changelog 0' "$work/studio.spec"
cp "$work/rpm/RPMS/x86_64/mosaic-studio-$version-1.x86_64.rpm" "$out/$stem.rpm"

mkdir "$tree/DEBIAN"
cat >"$tree/DEBIAN/control" <<EOF
Package: mosaic-studio
Version: $version-1
Architecture: amd64
Maintainer: Mosaic Studio <fazin-ahamed@users.noreply.github.com>
Section: utils
Priority: optional
Homepage: https://github.com/fazin-ahamed/Mosaic
Installed-Size: $(du -sk "$tree" | cut -f1)
Depends: libc6 (>= 2.43), libstdc++6 (>= 13), libgomp1, libxcb1, libxkbcommon-x11-0, libvulkan1, libfontconfig1, python3 (>= 3.11), systemd
Description: Native desktop app for local language models
 Mosaic Studio runs local GGUF models. The NVIDIA worker needs an sm_86
 GPU, its driver, CUDA 13 runtime and cuBLAS. See /opt/mosaic-studio/README.md.
EOF
dpkg-deb --root-owner-group -Zxz -z3 --threads-max=2 --build "$tree" "$out/$stem.deb"
mv "$tree/DEBIAN" "$work/control"

cp "$desktop" "$tree/"
cp studio/assets/mosaic-studio.svg "$tree/"
ln -s mosaic-studio.svg "$tree/.DirIcon"
cat >"$tree/AppRun" <<'EOF'
#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$here/opt/mosaic-studio/studio/mosaic-studio" "$@"
EOF
chmod 755 "$tree/AppRun"
mksquashfs "$tree" "$work/filesystem" -noappend -all-root -processors 2 -comp zstd -no-progress
cat "$runtime" "$work/filesystem" >"$out/$stem.AppImage"
chmod 755 "$out/$stem.AppImage"
