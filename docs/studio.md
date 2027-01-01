# Install and build Mosaic Studio

Use the [release archive for your platform](https://github.com/fazin-ahamed/Mosaic/releases/tag/v0.1.0) for a first run. The source archive contains the Studio project, inference overlays and guard. It leaves out generated libraries, weights, personal settings and research captures.

## Check a download

Compare the hash with the entry in `SHA256SUMS` on the same release. These packages are unsigned. The checksums detect damaged or mismatched files. They do not establish a publisher identity.

| Platform | Run beside the downloaded archive |
| --- | --- |
| PowerShell | `Get-FileHash .\Mosaic-Studio-0.1.0-windows-x86_64.zip -Algorithm SHA256` |
| macOS | `shasum -a 256 Mosaic-Studio-0.1.0-macos-arm64.tar.gz` |
| Linux | `sha256sum Mosaic-Studio-0.1.0-linux-x86_64.tar.gz` |

### Windows

Extract the ZIP, open the **Mosaic Studio** folder and run **Mosaic Studio.exe**. Keep the accompanying `runtime\windows` tree intact. The packaged worker uses Vulkan on x64. Use a vendor GPU driver with Vulkan support and the Visual C++ x64 runtime. SmartScreen can warn about unsigned software. Build from source if your device policy requires it.

### Apple silicon

Extract the archive and move **Mosaic Studio.app** to Applications. The Metal worker lives inside the app bundle. Intel Macs are outside this release. Gatekeeper may block the unsigned, unnotarized bundle. A local build is available below. The app checks actual GPU offload before accepting a GPU session.

### Linux

Extract the archive and run `./studio/Mosaic` in the **Mosaic Studio** folder. The app uses Vulkan for the interface and CUDA for the supplied inference worker. The GPU package targets NVIDIA compute capability 8.6. It needs a working `nvidia-smi`, CUDA 13 runtime and cuBLAS on the system library path, glibc 2.43 or later, Python 3.11+, systemd user scopes and cgroup v2. Test the package on a graphical desktop with the XKB, fontconfig, Wayland or X11 and Vulkan libraries.

The Linux guard reserves 10 GiB of host memory for other applications. Even a small CPU session requires at least 12 GiB of available RAM and 7.5 GiB of free NVIDIA memory for admission. Unified needs more headroom. A refused launch leaves the model files alone. See the device view, unload other models and check the worker log under `MOSAIC_HOME/runs`. Never run the worker outside its supervisor to bypass admission.

## Model setup

For a short setup test, use **Add model → Qwen2.5 0.5B Instruct**. The pinned Q4_K_M file is 491,400,032 bytes. Studio validates SHA-256 before publishing a download. Choosing the same revision and file lets it resume a partial transfer.

For the Mosaic Qwen4 pair, keep the following files in one folder and choose the folder or either part. Studio verifies the complete pair on import.

| Shard | SHA-256 |
| --- | --- |
| `Qwen4-35B-A3B-MSC-Unified-00001-of-00002.gguf` | `87cae82c67acc40c8445538827247fc6a501aba6b12b0e457d37af644eceb9e0` |
| `Qwen4-35B-A3B-MSC-Unified-00002-of-00002.gguf` | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Choose **Balanced** and start with 8K. Larger windows increase memory demand. Opening a 128K window alone does not test a full conversation. The [performance report](performance.md) explains the restored-context method and the experimental verifier.

## Build the native app

Use a current stable Rust toolchain with Cargo and the platform SDK. Keep `Cargo.lock` in place. The Windows and macOS source launchers use Python 3.12 and CMake to fetch a pinned llama.cpp tarball, verify its hash, apply Mosaic's overlays and build the worker. They also check for a usable device. No model is downloaded by the build.

**PowerShell in an x64 Visual Studio developer environment** needs MSVC, the Windows SDK and the Vulkan SDK including glslc. To reproduce the packaged backend, select Vulkan explicitly. Optional CUDA and HIP source backends need their own matching development toolchains.

```powershell
$env:MOSAIC_BACKEND = "vulkan"
py -3 studio\native.py --build-only
.\studio\Mosaic.cmd
```

**Apple silicon** needs the Xcode command line tools and Metal compiler. Use an arm64 Python interpreter.

```sh
python3 studio/native.py --build-only
./studio/Mosaic.command
```

**Linux** needs GPUI's Linux build dependencies. The [workflow](../.github/workflows/native.yml) records the packages used in CI. To enable local inference in a source build, copy `studio/runtime/linux-sm86-dist` from the extracted Linux release into the same location in the project. Studio checks each file against its embedded manifest.

```sh
cargo test --release --locked --manifest-path studio/Cargo.toml
cargo build --release --locked --manifest-path studio/Cargo.toml
./studio/Mosaic
```

Use `--inspect path/to/model.gguf` to read metadata and verify a file. Use `--smoke path/to/model.gguf --gpu` for an actual short arithmetic generation. A successful smoke run displays the answer 9 and releases the worker. Mac and Windows source users can pass those arguments through their launcher.

## Verification and release packaging

Native runners build the UI, run the Rust tests and use the executable to inspect a miniature GGUF. Separate native jobs build and launch the Metal and Vulkan workers with `--version`. Those checks do not run Qwen4 on a physical Mac or Windows GPU. Test hardware-specific memory use, long-context retrieval and output quality before relying on a device configuration.

All five [native jobs for the release binaries](https://github.com/fazin-ahamed/Mosaic/actions/runs/53187260885) passed. The extracted Linux archive ran both the Qwen2.5 starter and Qwen4 Unified on an RTX 3060. Each answered the arithmetic smoke test correctly and released its worker. The Unified run used the 8K Balanced profile, peaked at 4.253 GiB of cgroup memory and recorded zero worker swap. Shard verification and a paced cold load took several minutes. These are startup and generation checks, independent of the speculative benchmark.

The [packager](../scripts/package_studio.py) consumes verified workflow ZIPs and a relocated Linux CUDA runtime. The [relocator](../studio/linux_bundle.py) checks the original manifest, removes machine-specific runtime search paths and prints the new manifest. The Linux worker is a pinned development build. Building that exact CUDA overlay from an empty checkout still requires the matching upstream build tree.

Agent file writes and sandboxed test runs are Linux-only. Keep sensitive project files outside any folder you grant to the agent. Uninstalling the executable leaves your model library, drafts and history in the local application-data directory unless you remove them separately.
