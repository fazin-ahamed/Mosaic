# Install and build Mosaic Studio

Use the [release archive for your platform](https://github.com/fazin-ahamed/Mosaic/releases/tag/v0.3.0) for a first run. The source archive contains the Studio project, inference overlays and guard. It leaves out generated libraries, weights, personal settings and research captures.

## Check a download

Compare the hash with the entry in `SHA256SUMS` on the same release. The checksums detect damaged or mismatched files. The packages do not have a verified publisher signature.

| Platform | Run beside the downloaded archive |
| --- | --- |
| PowerShell | `Get-FileHash .\Mosaic-Studio-0.3.0-windows-x86_64-Setup.exe -Algorithm SHA256` |
| macOS | `shasum -a 256 Mosaic-Studio-0.3.0-macos-arm64.dmg` |
| Linux | `sha256sum Mosaic-Studio-0.3.0-linux-x86_64.AppImage` |

### Windows

Run **Setup.exe** to install for your Windows account. Open **Mosaic Studio** from Start. To remove it, use **Settings → Apps → Installed apps**. For a portable copy, extract the entire ZIP and keep the full `runtime` tree beside **Mosaic Studio.exe**. Install the GPU vendor's driver and Microsoft Visual C++ x64 runtime. SmartScreen can warn about unsigned software. From 0.2.0, the interface needs the Microsoft Edge WebView2 Runtime, which Windows 11 and current Windows 10 include. Setup installs it when it is missing. The portable copy tells you where to get it.

Open **Settings → This computer → GPU backend**. **Automatic** asks the bundled CUDA worker to enumerate devices once per launch. If it reports no CUDA device or the probe fails, Studio selects Vulkan. To switch manually, choose **Unload** in the model menu at the top right, select **CUDA** or **Vulkan**, then reopen the model. Studio saves this choice. An explicit selection stays in effect even if the model fails to fit. A GPU session must report both layer offload and a nonempty device buffer.

The Windows package includes separate Vulkan and CUDA workers. The CUDA 12.9 build targets Pascal (sm_61, including the GTX 1060) and Ampere (sm_86) and includes PTX. NVIDIA documents [Pascal compute capability](https://developer.nvidia.com/cuda/gpus/legacy), [Vulkan support](https://developer.nvidia.com/vulkan-driver) and the [CUDA 13 compiler change](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/). Start with a small model on 3–6 GiB cards. Hardware support alone cannot tell you whether a specific model fits.

The CUDA runtime and cuBLAS libraries are included for use with Mosaic Studio under the [NVIDIA CUDA Toolkit terms](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html). See the notices in `runtime\windows\build-unified-cuda\bin`.

### Apple silicon

Open the DMG and drag **Mosaic Studio** onto **Applications**, then eject the image. The Metal worker lives inside the app bundle. This arm64 build uses ad hoc signatures for local integrity. It has no Developer ID signature or notarization, so Gatekeeper may block it. A local build is available below.

### Linux

Pick one format. Both system packages add **Mosaic Studio** to the application menu and install the `mosaic-studio` command. They keep Studio in `/opt/mosaic-studio` and leave the user library separate.

| Format | Install or start |
| --- | --- |
| RPM | `sudo dnf install ./Mosaic-Studio-0.3.0-linux-x86_64.rpm` |
| DEB | `sudo apt install ./Mosaic-Studio-0.3.0-linux-x86_64.deb` |
| AppImage | `chmod +x Mosaic-Studio-0.3.0-linux-x86_64.AppImage && ./Mosaic-Studio-0.3.0-linux-x86_64.AppImage` |
| Archive | Extract the folder and run `./studio/Mosaic` inside it. |

All four formats use CUDA for the supplied inference worker. From 0.2.0, the interface uses the system's WebKitGTK 4.1 and GTK 3 libraries, including in the AppImage. Packages target NVIDIA compute capability 8.6 and need working `nvidia-smi`, CUDA 13 runtime and cuBLAS on the system library path, glibc 2.43 or later, Python 3.11+, systemd user scopes and cgroup v2. The AppImage also needs FUSE for mounting. On systems without FUSE, use `--appimage-extract-and-run`. Use a graphical desktop with Wayland or X11.

The Linux guard reserves 10 GiB of host memory for other applications. Even a small CPU session requires at least 12 GiB of available RAM and 7.5 GiB of free NVIDIA memory for admission. Unified needs more headroom. A refused launch leaves the model files alone. See the device view, unload other models and check the worker log under `MOSAIC_HOME/runs`. Never run the worker outside its supervisor to bypass admission.

## Automatic memory placement in 0.1.3

Choose **DFlash2** for greedy chat with the verified Qwen4 Unified pair. Keep the RAM limit on Auto to let Studio use spare memory. A manual limit always takes priority. Unload and reopen the model to recalculate placement after another app frees memory.

On devices that report dedicated GPU memory, the bundled worker can put two of the five draft layers on the CPU when less than 10 GiB of VRAM is free. Studio checks for room for the entire draft and a 512 MiB safety margin above the base allocation first. CPU drafting can slow replies. Devices without a separate VRAM reading keep the backend's normal placement.

The Linux development checkout can also select the local sm_86 CUDA verifier at 8K. It needs the original verified checkpoint, CUDA overlays, packed proposer and worker dependencies. The worker checks their identities at startup. With these files installed, no environment flags are needed. Set `MOSAIC_PACKED_DRAFT=0` before launch to use the previous development profile. The portable packages continue to use the bundled Q4_K_M draft. Balanced keeps its own generation settings.

## Check for updates

Choose **Settings → Updates → Check now**. Studio checks the public GitHub release feed daily when idle. You can turn off **Check daily**. **Remind me tomorrow** postpones the prompt for 24 hours, even across restarts.

**Download** gets the installer for your platform. Studio checks its size and SHA-256 against the published release. **Install** opens the installer on Windows, macOS, DEB or RPM systems. A writable AppImage replaces itself. Reopen Studio to use the new version. A Linux source checkout or extracted archive offers a separate AppImage and preserves your current installation.

## Model setup

**Models → +** suggests [Qwen4 35B A3B MSC Unified](https://huggingface.co/fazinahamed/Qwen4-35B-A3B-MSC-Unified), a 31.2 GiB download. For a short setup test, paste `Qwen/Qwen2.5-0.5B-Instruct-GGUF` into the box, choose **Find** and download the Q4_K_M file. Studio validates SHA-256 before publishing a download. Choosing the same revision and file lets it resume a partial transfer.

For the Mosaic Qwen4 pair, keep the following files in one folder and choose the folder or either part. Studio verifies the complete pair on import.

| Shard | SHA-256 |
| --- | --- |
| `Qwen4-35B-A3B-MSC-Unified-00001-of-00002.gguf` | `87cae82c67acc40c8445538827247fc6a501aba6b12b0e457d37af644eceb9e0` |
| `Qwen4-35B-A3B-MSC-Unified-00002-of-00002.gguf` | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Choose **Balanced** and start with 8K. Larger windows increase memory demand. Opening a 128K window alone does not test a full conversation. The [performance report](performance.md) explains the restored-context method and the experimental verifier.

### DFlash2 chat

Open the verified pair and select **Mode → DFlash2 → Load**. Studio checks the included draft's SHA-256 and verifies its initialization in the local worker. If the check fails, reinstall the complete package or choose Balanced. No separate server or draft download is needed in a binary install.

DFlash2 supports the 8K, 16K, 32K, 64K and 128K setup choices. It uses greedy chat, keeps prompt caching off and can answer differently from Balanced. The bundled draft uses intermediate features of Qwen4 35B A3B. Other GGUF models use their own metadata, tokenizer and standard worker. Changing tool permissions keeps the current model and context window loaded.

On a Linux sm_86 development machine with the original Unified files and the local CUDA research runtime, DFlash2 uses the cached verifier at every context size. In other setups it can read experts from the drive, so replies can be slow. Studio says so before you load. **Adaptive expert cache** sizes the cache at launch within the configured RAM and GPU budgets. **Resident experts** requires more free memory. This verifier checks greedy tokens against its own target. Its output can differ from the packaged Balanced profile. Use `--dflash --bundled` to test the portable draft explicitly.

With the 0.3.0 verifier, **GPU memory** offers **6 GB** and **8 GB**. The smaller size is the default. The larger one is faster at 128K and needs 9.5 GiB of free GPU memory. At 16K, 32K and 64K, DFlash2 loads this verifier's 128K window, so those sizes use the same memory as 128K. Other builds of the verifier are used if the new one is missing. Set `MOSAIC_WIDE=0` to skip it.

### Local server

This is part of 0.2.0. Open **Server → Start** to let other apps use your models. The base URL is `http://localhost:8642/v1`. Chats in Studio and requests from other apps share one loaded model.

```sh
curl http://localhost:8642/v1/models
curl http://localhost:8642/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "MODEL_NAME", "messages": [{"role": "user", "content": "Hello"}]}'
```

| Path | Format |
| --- | --- |
| `/v1/models` | OpenAI model list |
| `/v1/chat/completions`, `/v1/completions`, `/v1/responses` | OpenAI, with streaming |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic |

- **Load models on request** loads the model a request names, or the last one you used.
- **Require API key** rejects requests without the key shown on the page.
- **Other devices can connect** listens on your network and always requires the key. Traffic is plain HTTP, so use it only on a network you trust.
- **Websites can connect** allows pages from other origins. Local pages and desktop apps work without it.

DFlash2 always uses greedy decoding, including for requests that ask for another temperature. The request list keeps the path, status and token counts. It does not store prompts or replies.

### Chat and tool permissions

Use the permissions control in the message box. Switching permissions or sending a tool request keeps the active worker and its decoding profile. Studio tells the model the host operating system and CPU architecture. Existing Chat and Agent histories appear together. Changing permissions preserves the conversation. Add a project by dropping a folder into the chat or using **Folder**. Chats with a folder are grouped under **Projects**. Start a new chat for another folder.

- **Chat** disables new tool calls. **Ask first** prompts before a file operation or a supported test.
- **Read only** permits listing and reading files and using the calculator.
- **Full access** allows all supported project tools automatically. This includes file replacement and, on Linux, sandboxed Python test discovery. Keep sensitive files out of the chosen folder. The model has no arbitrary shell tool.
- **Choose per tool** lets you choose Off, Ask or Allow for each available tool. The tool list follows the host platform. File edits retain a before-image for undo and check for intervening changes.

If a text reply reaches its limit, the partial text stays in the thread. Type **Continue** for more. An incomplete tool request gets one shorter retry. Studio only runs complete, validated calls.

### Memory and unloading

Open the model menu at the top right and choose **Unload** to release a local worker. With an external server, **Disconnect** leaves that server running. Finish or stop a pending response first. Chat history and original model files stay in place.

**RAM limit** applies on the next local load and persists across launches. **Auto** follows available memory. Drag the slider to set a limit in whole GiB. The memory map shows estimated use against the working budget, plus memory used by other apps. When replacing a loaded model, Studio plans against its pre-load snapshot and checks resources again after unloading.

- Linux caps the worker at the smaller of the requested limit and available RAM minus 10 GiB. Auto requests 10 GiB. At 80% of the cap Linux starts reclaiming pages. A 4 GiB cap therefore gives a 3.2 GiB working budget if enough RAM is available. The cap includes file cache and excludes the Studio interface. **Low RAM** maps expert weights on demand and uses the 6 GiB GPU profile. Expect more disk reads. The estimate for mapped weights is a startup minimum.
- Windows and macOS reserve 2 GiB for the system. A manual limit stops the worker when its sampled resident memory exceeds the setting. The 250 ms sampling interval allows brief overshoots. Dedicated video memory is separate. The native worker chooses layer placement at launch.

On Linux, Studio watches NVMe temperature readings during local use. At 64 °C composite or 82 °C on Sensor 1, it warns you and paces large file checks and mapped reads. Pauses increase as the drive gets hotter. Turn pacing on or off in **Settings → This computer → Pace SSD reads**. The emergency cutoff remains active at 70 °C composite or 85 °C on Sensor 1. The check covers all NVMe drives reporting those sensor labels. Windows and macOS lack this sensor integration. The Unified idle timeout is 15 minutes. Lasting memory pressure releases an idle model after a minute, or after five seconds when less than 9 GiB is available. Typing a message counts as use.

## Build the native app

Use a current stable Rust toolchain with Cargo and the platform SDK. Keep `Cargo.lock` in place. The Windows and macOS source launchers use Python 3.12 and CMake to fetch a pinned llama.cpp tarball, verify its hash, apply Mosaic's overlays and build the worker. They also check for a usable device. The Cargo build downloads no model. To enable DFlash2 in a source checkout, copy the release's `runtime/dflash2` folder into `studio/runtime/dflash2`. The packaging script uses that file when present, or fetches the [pinned draft](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/tree/66d7eb473e4a26ce6331e7cf78a2551b439e341a) and verifies its checksum. The license and attribution ship with the draft.

**PowerShell in an x64 Visual Studio 2022 developer environment** needs MSVC and the Windows SDK. Vulkan needs the Vulkan SDK including glslc. CUDA needs Ninja and a compatible toolkit. For a GTX 1060, use CUDA 12.9. Set `MOSAIC_BACKEND` to `cuda` or `vulkan` to build that worker. The packaged app includes both. The optional HIP worker requires its own development toolchain.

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

**Linux** needs the WebKitGTK 4.1 and GTK 3 development packages. The [workflow](../.github/workflows/native.yml) records the packages used in CI. To enable local inference in a source build, copy `studio/runtime/linux-sm86-dist` from the extracted Linux release into the same location in the project. Studio checks each file against its embedded manifest.

```sh
cargo test --release --locked --manifest-path studio/Cargo.toml
cargo build --release --locked --manifest-path studio/Cargo.toml
./studio/Mosaic
```

The interface lives in `studio/ui` as plain JavaScript modules and is embedded in the executable, so there is no separate web build. `python3 studio/window_check.py studio/target/release/mosaic-studio screenshots` opens the built app with a temporary library, calls its server and saves screenshots.

Use `--inspect path/to/model.gguf` to read metadata and verify a file. Use `--smoke path/to/model.gguf --gpu` for an actual short arithmetic generation. A successful smoke run displays the answer 9 and releases the worker. Mac and Windows source users can pass those arguments through their launcher.

Use `--check-dflash` to verify the installed draft offline. Use `--smoke path/to/first-shard.gguf --dflash --ram-gib 4` to exercise generation with a 4 GiB worker limit on a compatible Linux host. Omit the limit for Auto. The test streams an arithmetic answer, then checks draft acceptance and a calculator tool request on the same worker. Linux `--low-ram` selects the separate serial profile. Development-only `--dflash --research` and `--dflash --paged` require the original research assets.

## Verification and release packaging

The [native jobs](https://github.com/fazin-ahamed/Mosaic/actions/runs/53201512151) build the UI, run Rust tests, inspect a miniature GGUF and build the Vulkan and Metal workers. The [Windows CUDA job](https://github.com/fazin-ahamed/Mosaic/actions/runs/53190418095) uses the pinned Windows toolkit. Hardware-specific memory use, long-context retrieval and output quality still need testing on physical Mac and Windows GPUs.

On Linux with an RTX 3060, the extracted 0.1.2 AppImage ran the Qwen2.5 0.5B starter with a 4K window. It matched all three cache trials, answered the arithmetic smoke test correctly and released the worker. The worker cgroup peaked at 0.718 GiB with zero worker swap. A separate packaged UI test kept one worker through a chat reply, a calculator call (17 × 23 = 391) and a return to chat. The title-bar Unload button released it. The RPM and DEB were installed and removed in isolated roots with dependency checks skipped. Their desktop entries passed validation, and their payloads matched the extracted AppImage. These checks cover startup and packaging. They do not measure sustained throughput.

On the same RTX 3060, the 0.1.2 AppImage opened the Qwen4 Unified pair with **Low RAM**, an 8K window and a 4 GiB worker cap. Peak cgroup usage was 3.201 GiB with zero worker swap. The largest sampled increase in total GPU memory use over the pre-load reading was 5,331 MiB. Other applications share that counter. The arithmetic request returned 9 in 51.6 seconds after loading, including 49.9 seconds for the 37-token prompt. The drive was warm and pacing was enabled. Two generated tokens are too few to estimate sustained speed.

With the same 8K window and 4 GiB cap, the bundled DFlash2 worker answered 9, matched one frozen Balanced answer and completed a calculator call for 17 × 23 on the same session. Peak worker cgroup use was 3.201 GiB with zero worker swap. The sampled GPU increase reached 7,165 MiB. The 10-token comparison accepted 6 of 9 proposed tokens and the server reported 0.80 decode tokens/s. The 30-token calculator action accepted 18 of 33 and ran at 1.45 decode tokens/s. Pacing was enabled. A prior local build of the same revision stopped during upload due to system-wide swapping. These runs used very short prompts and do not establish output parity or 128K performance.

The [Linux smoke test record](../artifacts/goal_loop/run-20270102-dflash/release-smoke.json) includes successful sessions and interrupted attempts.

The earlier 0.1.0 Linux archive also ran Qwen4 Unified on the RTX 3060. That run used the 8K Balanced profile, peaked at 4.253 GiB of cgroup memory and recorded zero worker swap. Shard verification and a paced cold load took several minutes.

### Rebuild the downloads

Run [Studio installer](../.github/workflows/installers.yml) with the successful Native Studio run ID and the desired OS. Windows also takes the Native Windows CUDA run ID. The workflow verifies each artifact digest before packaging. The [Mac job](https://github.com/fazin-ahamed/Mosaic/actions/runs/53202760392) mounts the disk image, validates the bundle and runs the Metal worker from the mounted volume. The [Windows job](https://github.com/fazin-ahamed/Mosaic/actions/runs/53202763625) installs the app, checks the Start menu shortcut, starts both workers with `--version` and uninstalls the app.

The Linux option reuses the published 0.1.2 CUDA worker after checking its hashes, then builds all four formats and opens the app from the extracted AppImage. To package by hand on Linux, place the native Studio ZIP in `inputs/studio-ubuntu-24.04.zip` and the nine files matching [the runtime manifest](../studio/msc-dist.sha256) in `inputs/linux-runtime`. Use a fresh output directory. The packaging script needs desktop-file-utils, rpmbuild, dpkg-deb, mksquashfs and the [x86-64 AppImage type 2 runtime](https://github.com/AppImage/type2-runtime/commit/fedfad51acc2860b2916a1eef32ba4a500ff31ef) built at `fedfad5`. It checks the runtime digest before use.

```sh
python3 scripts/package_studio.py linux inputs dist --llama /path/to/matching/llama.cpp
bash scripts/packaging/linux.sh dist /path/to/runtime-x86_64
```

The [packager](../scripts/package_studio.py) consumes verified workflow ZIPs and a relocated Linux CUDA runtime. The [relocator](../studio/linux_bundle.py) checks the original manifest, removes machine-specific runtime search paths and prints the new manifest. The Linux worker is a pinned development build. Building that exact CUDA overlay from an empty checkout still requires the matching upstream build tree.

Sandboxed Python test execution requires Linux with bubblewrap and user namespaces. Keep sensitive project files outside any folder you attach to a chat. Uninstalling the executable leaves your model library, drafts and history in the local application-data directory unless you remove them separately.
