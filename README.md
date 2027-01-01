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

Mosaic Studio is a native desktop app built with Rust and GPUI. Pick a GGUF file or a complete set of shards. Studio reads the model metadata, estimates memory at your chosen context length and starts the inference worker for you.

## Download 0.1.1

Choose the download for your machine. Studio starts its own local worker. You don't need WSL, Docker or a separately managed server.

| System | Download | Open |
| --- | --- | --- |
| Windows x64 · CUDA and Vulkan | [Setup.exe](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-windows-x86_64-Setup.exe) · [Portable ZIP](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-windows-x86_64.zip) | Open **Mosaic Studio** from Start. |
| Apple silicon · Metal | [DMG](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-macos-arm64.dmg) · [Archive](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-macos-arm64.tar.gz) | Drag **Mosaic Studio** into Applications. |
| Linux x86-64 · CUDA 13 | [AppImage](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-linux-x86_64.AppImage) · [RPM](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-linux-x86_64.rpm) · [DEB](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-linux-x86_64.deb) · [Archive](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.1.1/Mosaic-Studio-0.1.1-linux-x86_64.tar.gz) | Launch the AppImage or install a package and open **Mosaic Studio**. |

**Windows** includes both workers. **Preferences → GPU backend → Auto** tries CUDA first and chooses Vulkan if the CUDA worker cannot list an NVIDIA device. You can also select either backend yourself. The CUDA 12.9 build includes the GTX 1060 target. Install your GPU driver and the Microsoft Visual C++ x64 runtime. A separate CUDA toolkit is unnecessary.

**Linux** targets NVIDIA **sm_86**, including the RTX 3060. All formats need glibc 2.43+, CUDA 13 libraries, Python 3.11+ and a systemd user session. Portable archives need the entire extracted folder. The packages have no publisher signature and the Mac app is not notarized. Check the [release files and checksums](https://github.com/fazin-ahamed/Mosaic/releases/tag/v0.1.1).

## Your first conversation

1. Open **Add model**. Choose a local GGUF or select **Qwen2.5 0.5B Instruct** for a small starter download. Model weights are separate.
2. Choose a context window. The memory map shows what the weights and conversation history will use. Start with **Balanced** for the verified Qwen4 Unified pair.
3. Choose **Open chat**. For standard GGUFs, **Mosaicify & chat** first compares prompt caching against a reference run. **Use original** skips that test.
4. Open **Compare** to see your own measurements. **My models** keeps saved settings for the next session.

For **Qwen4-35B-A3B MSC Unified**, keep both original shards together. Select either shard and let Studio check both SHA-256 hashes. The files total 31.15 GiB on disk. Repacking or renaming another quantization will not make it compatible.

## Work with Agent

Continue a conversation, queue the next request and review tool calls in the same thread. Choose a project folder to give the agent access to files. Reads ask for permission by default. Reviewed writes, undo and sandboxed tests are Linux features in this release.

Studio stores conversations, drafts, tool output and undo data in a local plain-text library. Set `MOSAIC_HOME` to choose a different location. Downloading models contacts Hugging Face. Local inference uses a loopback worker with a temporary access key.

## What the performance numbers mean

The desktop release starts with the serial Unified worker. On a development checkout, DFlash2 can propose several tokens and run the target verifier across them together. The verifier still determines what gets emitted. It uses its own reference path, which can produce different answers from Balanced.

The [benchmark report](https://github.com/fazin-ahamed/Mosaic/blob/main/docs/performance.md) lists the hardware, memory limits, exact comparisons and time spent restoring long contexts. A 128K window is a capacity setting. Throughput depends on how much of that window is occupied, the prompt, the model and the available cache.

## Inside the repository

- [Studio](studio) contains the GPUI interface, model library, agent and worker supervision.
- [Native backends](research/qwen4-35b-a3b/frontier/refresh/publish/runtime) apply the Mosaic overlays to a pinned llama.cpp source tree.
- [Expert verification](research/qwen4-35b-a3b/spec) contains the CUDA research worker, placement logic and parity checks.
- [Apple experiments](research/qwen4-35b-a3b/frontier/refresh/publish/mlx) contain the MLX, Metal and ANE experiments. They are separate from the packaged Metal worker.
- [Linux supervision](mosaicvm/runtime/governor.py) handles memory admission, isolation and pressure stops.

For a small checkout, use the **Studio source** archive from the release. The full Git history includes earlier MosaicVM research. [Native build instructions and hardware limits](https://github.com/fazin-ahamed/Mosaic/blob/main/docs/studio.md) explain which parts you can reproduce without the development model files.
