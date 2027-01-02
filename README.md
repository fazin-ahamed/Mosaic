<p align="center">
  <img src="studio/assets/mosaic-studio.svg" width="84" height="84" alt="">
</p>

<h1 align="center">Mosaic Studio</h1>

<p align="center">Run AI models on your own computer, even ones that don't fit on your GPU.</p>
<p align="center">
  <a href="https://github.com/fazin-ahamed/Mosaic/releases/latest"><strong>Download</strong></a> ·
  <a href="#how-to-install">Install</a> ·
  <a href="#can-i-use-other-models">Other models</a> ·
  <a href="docs/studio.md">Guide</a> ·
  <a href="docs/performance.md">Benchmarks</a>
</p>

Mosaic Studio is a desktop app for chatting with local models. Pick a GGUF file, and before you load it you can see how much GPU memory and RAM it's going to take. You can also let the model work on a folder of yours, or connect your other apps to it.

It has its own engine for one big model, Qwen4 35B A3B. That model is 31 GiB on disk, which is way more than most graphics cards can hold. Qwen4 is made of lots of small parts called experts and only uses a few of them for each token, so on Linux, Mosaic keeps the busy ones on your GPU and the rest in RAM or on your SSD. On Windows and Mac it splits the model by whole layers for now.

<img src="docs/models.png" width="820" alt="The Models page, showing how much GPU memory and RAM Qwen4 35B A3B will use">

## How to install

Grab the download for your computer. You don't need WSL, Docker or a separate server.

| System | Download |
| --- | --- |
| Windows x64 | [Setup.exe](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-windows-x86_64-Setup.exe) · [Portable ZIP](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-windows-x86_64.zip) |
| Mac with Apple silicon | [DMG](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-macos-arm64.dmg) · [Archive](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-macos-arm64.tar.gz) |
| Linux x86-64 | [AppImage](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.AppImage) · [RPM](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.rpm) · [DEB](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.deb) · [Archive](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/Mosaic-Studio-0.3.0-linux-x86_64.tar.gz) |

If you're on **Windows**, run the setup and open Mosaic Studio from Start. You need your GPU driver and the Microsoft Visual C++ x64 runtime. It tries CUDA first and switches to Vulkan if it can't find an NVIDIA card. SmartScreen might warn you, since the app isn't signed.

If you're on a **Mac**, drag the app into Applications. It isn't notarized, so macOS may block it the first time.

**Linux** is pickier for now. The included worker is for NVIDIA sm_86 cards like the RTX 3060, and it needs CUDA 13, glibc 2.43+, Python 3.11+ and a systemd user session. If you use the portable archive, keep the whole folder together.

Something not working? The [guide](docs/studio.md) goes through each system, and the [checksums](https://github.com/fazin-ahamed/Mosaic/releases/download/v0.3.0/SHA256SUMS) are there if you want to check your download.

## Your first chat

1. Open **Models** and add a GGUF file. Don't have one? Click **+** and pick our **Qwen4 35B A3B**, which is the one Mosaic is made for. It's a 31 GiB download, so if you just want to try the app, paste the Hugging Face link of a smaller GGUF instead.
2. Pick a context size. This is how much of the conversation the model can see at once, and bigger sizes use more memory. The blocks show what fits.
3. Press **Load** and start chatting.

When you're done, open the model name at the top right and hit **Unload** to get your memory back. Your chats stay. If you want Mosaic to use less RAM, drag the **RAM limit** slider before you load.

## Can I use other models?

Yes! Chats, the memory map, folders and the local server work with other GGUF language models too. Those run on a standard llama.cpp worker though, so the Mosaic engine won't make them any faster or smaller. They're loaded all on your GPU or all on your CPU, so if one doesn't fit on your card, it'll be slower.

| | Mosaic engine | Any other GGUF |
| --- | --- | --- |
| Model | Qwen4 35B A3B, MSC Unified files only | Text models that llama.cpp supports |
| Split over GPU, RAM and SSD | Yes, by expert on Linux and by layer on Windows and Mac | No |
| DFlash2 drafting | Yes | No |
| Chat, folders and local server | Yes | Yes |

Why just the one? The engine is built around Qwen4's layers and the exact way those two files are packed, and DFlash2 is a small helper model trained to guess what Qwen4 will say next. Even another Qwen4 35B download runs the standard way. Studio checks the SHA-256 of both files, so renaming one won't work.

The expert splitting idea could work for other mixture-of-experts models, but each one would need its own packing, GPU code and testing. Speeding it up with DFlash2 would take a new draft model as well. Models that aren't mixture-of-experts don't have experts to split at all.

You can download the Unified files from inside the app or from [Hugging Face](https://huggingface.co/fazinahamed/Qwen4-35B-A3B-MSC-Unified). If you get them yourself, keep both in the same folder and pick either one. Studio finds the other.

## Use it from your other apps

Open **Server**, press **Start** and point your editor, script or chat app at `http://localhost:8642/v1`. It speaks the OpenAI API, so most apps that let you change the base URL should work. **Connect an app** has examples you can copy.

Only your own computer can reach it by default. If you let other devices in, they always need a key. [More about the server](docs/studio.md#local-server).

## Let it work on your files

Add a folder to a chat and the model can read and edit files in it. You choose how much it's allowed to do: **Ask first**, **Read only**, **Full access**, or pick for each tool.

Be careful with **Full access**. It can overwrite small text files without asking, and on Linux it can run Python tests in a sandbox. You can look at each step and undo file changes from the chat, but only use it on folders you trust it with.

## How fast is it?

On one RTX 3060 12 GB, with about 128K tokens already in the conversation:

| | Before | 0.3.0, 6 GB mode | 0.3.0, 8 GB mode |
| --- | ---: | ---: | ---: |
| Tokens per second | 36 | 45 to 55 | 69 to 75 |
| GPU memory | 7.3 GiB | 6.0 GiB | 7.4 GiB |
| RAM | 3.1 GiB | 4.5 to 4.8 GiB | 4.3 to 4.9 GiB |

**These numbers aren't from the downloads above.** They come from a faster version of the engine that only runs from a source setup on Linux right now, with extra files that aren't in the packages. The downloads have DFlash2 too, but an older and simpler version of it.

We ran five test prompts twice in each mode, and every token matched the slow reference run. The time to read the 128K tokens in the first place isn't counted. It also slows down when your RAM is nearly full, and one run dropped to 29 when another program took the memory. The [benchmark page](docs/performance.md) has every test and how it was done.

To try DFlash2 yourself, choose **Mode → DFlash2**. It's still experimental. It always picks the most likely next token, so replies can be different from Balanced.

## Privacy

Models run on your machine, and your chats are saved there as plain text. Studio goes online when you download a model from Hugging Face or check for updates. If you connect it to a server somewhere else, your messages go to that server. Set `MOSAIC_HOME` if you want your chats kept in a different folder.

## Repository

| Part | Where |
| --- | --- |
| Desktop app, local server and agent | [studio](studio) |
| llama.cpp changes for each system | [runtime](research/qwen4-35b-a3b/frontier/refresh/publish/runtime) |
| The fast Linux engine | [spec](research/qwen4-35b-a3b/spec) |
| MLX, Metal and Neural Engine experiments | [mlx](research/qwen4-35b-a3b/frontier/refresh/publish/mlx) |
| Memory and temperature limits on Linux | [governor.py](mosaicvm/runtime/governor.py) |

Want to build it? [Start here](docs/studio.md#build-the-native-app). The full Git history has a lot of older research in it, so the source archive on the [release page](https://github.com/fazin-ahamed/Mosaic/releases/latest) is a much smaller download.
