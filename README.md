<p align="center">
  <img src="studio/assets/mosaic-studio.svg" width="84" height="84" alt="">
</p>

<h1 align="center">Mosaic Studio</h1>

<p align="center">Run local language models, compare settings and work with an agent on your own files.</p>
<p align="center">
  <a href="https://github.com/fazin-ahamed/Mosaic/releases/latest"><strong>Download Studio</strong></a> ·
  <a href="https://github.com/fazin-ahamed/Mosaic/blob/main/docs/studio.md">Build and troubleshoot</a> ·
  <a href="https://github.com/fazin-ahamed/Mosaic/blob/main/docs/performance.md">Performance and verification</a>
</p>

Mosaic Studio is a desktop app built with Rust and Tauri. Pick a GGUF file or a complete set of shards. Studio reads the model metadata, estimates memory at your chosen context length and starts the inference worker for you.

## Download 0.3.0

Choose the download for your machine. Studio starts its own local worker. You don't need WSL, Docker or a separately managed server.

| System | Download | Open |
| --- | --- | --- |
| Windows x64 · CUDA and Vulkan | [Setup.exe](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-windows-x86_64-Setup.exe) · [Portable ZIP](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-windows-x86_64.zip) | Open **Mosaic Studio** from Start. |
| Apple silicon · Metal | [DMG](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-macos-arm64.dmg) · [Archive](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-macos-arm64.tar.gz) | Drag **Mosaic Studio** into Applications. |
| Linux x86-64 · CUDA 13 | [AppImage](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.AppImage) · [RPM](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.rpm) · [DEB](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.deb) · [Archive](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.tar.gz) | Launch the AppImage or install a package and open **Mosaic Studio**. |

**Windows** includes both workers. **Settings → This computer → GPU backend → Automatic** tries CUDA first and chooses Vulkan if the CUDA worker cannot list an NVIDIA device. You can also select either backend yourself. The CUDA 12.9 build includes the GTX 1060 target. Install your GPU driver and the Microsoft Visual C++ x64 runtime. A separate CUDA toolkit is unnecessary.

**Linux** targets NVIDIA **sm_86**, including the RTX 3060. All formats need glibc 2.43+, CUDA 13 libraries, Python 3.11+ and a systemd user session. Portable archives need the entire extracted folder. The packages have no publisher signature and the Mac app is not notarized. Check the [release files and checksums](https://github.com/fazin-ahamed/Mosaic/releases/tag/v0.3.0).

## Your first conversation

1. Open **Models**. Choose a local GGUF or add **Qwen2.5 0.5B** for a small starter download. Supply the main model separately.
2. Choose a context window. The memory map shows the model, its context, your other apps and what stays free. Start with **Balanced** for the verified Qwen4 Unified pair.
3. Choose **Load**, then start a chat. For standard GGUFs, **Load and check caching** in the model's **⋯** menu first compares prompt caching against a reference run. **Load without caching** skips it.
4. Open the model name at the top right and choose **Unload** to free the worker's memory and keep your chat. **Settings → Benchmarks** shows saved measurements for standard GGUFs.

**RAM limit** applies to the next local model you open. Leave it on **Auto** or drag the slider to set a limit in GiB. The memory map compares the estimate with the worker budget. Installed RAM appears separately. On Linux, **Low RAM** loads Unified experts on demand and can trade speed for memory.

For **Qwen4-35B-A3B MSC Unified**, keep both original shards together. Select either shard and let Studio check both SHA-256 hashes. The files total 31.15 GiB on disk. Repacking or renaming another quantization will not make it compatible.

## Use your model from other apps

Version 0.2.0 adds a local server that speaks the OpenAI API. Open **Server**, choose **Start** and point an app at `http://localhost:8642/v1`. Editors, scripts and chat apps that accept a custom base URL can use it. The page shows the model name. **Connect an app** has ready-made examples. [Server options](docs/studio.md#local-server) cover keys and access from other devices.

## Use tools in a chat

Open the permissions menu in the message box. Choose **Ask first**, **Read only**, **Full access** or **Choose per tool** in the same conversation. Attach a project folder to enable file tools. Studio includes the host operating system and architecture in its instructions to the model.

**Full access** lets the model use supported tools in the selected project without approval, including overwriting small text files and running sandboxed Python tests on Linux. Choose a trusted project. You can inspect the steps and undo writes from the conversation. Switch back to **Chat** to stop new tool calls.

Studio stores conversations, drafts, tool output and undo data in a local plain-text library. Set `MOSAIC_HOME` to choose a different location. Downloading models contacts Hugging Face. Local inference uses a loopback worker with a temporary access key.

## What the performance numbers mean

Open **Models → Qwen4 35B A3B → Mode → DFlash2**. The binary packages include a [240 MB draft model](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/tree/66d7eb473e4a26ce6331e7cf78a2551b439e341a). It proposes up to three tokens at a time for Unified to verify. You can choose 8K, 16K, 32K, 64K or 128K if memory allows.

DFlash2 is experimental and uses greedy decoding. Output can differ from Balanced. Tools use the loaded worker. Other GGUFs use standard decoding because the draft depends on Qwen4's internal layers.

**Studio 0.1.3 source build.** When a dedicated GPU is short on space and RAM is available, Studio can put part of the bundled draft on the CPU. A provisioned Linux sm_86 development checkout can also use the adaptive expert cache with Qwen4 Unified at 8K. It keeps frequently used experts on the GPU and moves others to RAM within the worker limit. That path requires additional local CUDA libraries and uses a different verifier from the portable packages.

**Studio 0.3.0 source build.** The same local verifier now checks up to eight tokens per step and keeps to about 6 GB of GPU memory unless you choose 8 GB. In five restored 128K conversations on one RTX 3060 it decoded at 69 to 75 tokens/s with the 8 GB setting and 45 to 55 with 6 GB. The previous verifier reached 36. All generated tokens matched. Speed depends on free RAM. The portable packages do not include this verifier.

The [benchmark report](https://github.com/fazin-ahamed/Mosaic/blob/main/docs/performance.md) lists the hardware, memory limits, exact comparisons and time spent restoring long contexts. A 128K window is a capacity setting. Throughput depends on how much of that window is occupied, the prompt, the model and the available cache.

## Inside the repository

- [Studio](studio) contains the Tauri interface, model library, local server, agent and worker supervision.
- [Native backends](research/qwen4-35b-a3b/frontier/refresh/publish/runtime) apply the Mosaic overlays to a pinned llama.cpp source tree.
- [Expert verification](research/qwen4-35b-a3b/spec) contains the CUDA research worker, placement logic and parity checks.
- [Apple experiments](research/qwen4-35b-a3b/frontier/refresh/publish/mlx) contain the MLX, Metal and ANE experiments. They are separate from the packaged Metal worker.
- [Linux supervision](mosaicvm/runtime/governor.py) handles memory admission, isolation and pressure stops.

For a small checkout, use the **Studio source** archive from the release. The full Git history includes earlier MosaicVM research. [Native build instructions and hardware limits](https://github.com/fazin-ahamed/Mosaic/blob/main/docs/studio.md) explain which parts you can reproduce without the development model files.
