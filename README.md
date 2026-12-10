# ReadOut

1.3.1: Integrity & reliability fixes: removed the 30,000-char truncation on document-to-MP3 chapters, fixed producer queue-full audio drops on normal completion, fixed playback-failure producer hang/lock retention, added collision-free batch output directories & stale MP3 cleanup, fixed percent-encoded EPUB paths (`%20`, non-ASCII) with missing-item warnings, tracked actual *played* (not pre-buffered) sentence index for Previous/Next navigation, and added `pyproject.toml`.

1.3.0: Added EPUB document conversion, automatic PDF running header/footer stripping, optional single-MP3 chapter merging & `.m3u8` playlists, Kokoro DirectML session tuning + first-run DirectML-vs-CPU auto-benchmark, larger offline conversion chunking, Previous/Next sentence controls (`Ctrl+Alt+Left` / `Ctrl+Alt+Right`), live tray conversion progress & quick "Open last MP3 folder", pinned Windows wheel versions, and slimmer bundle packaging.

1.2.4: Fixed `AttributeError: 'c_wchar_Array_32768' object has no attribute 'raw'` in the Windows Open File dialog (`_split_multisz`) that broke tray "Convert document to MP3...".

1.2.3: Fixes across document-to-MP3 conversion (PDF bookmark parsing & page-index chapter splitting, streaming MP3 encoding, dialog logging & COM cleanup, cancellation without truncated MP3s), concurrency & Win32 tray reliability, Kokoro DirectML fallback/locking, resumable model downloads, and C launcher buffer safety.

1.2.2: Kokoro DirectML loads a patched `kokoro-v1.0-dml.onnx` so the depthwise ConvTranspose nodes run on the GPU; CPU still uses the original file and remains the fallback.

ReadOut was formerly KoloRead. A `config.json` from a KoloRead folder still loads if you copy it next to `ReadOut.exe` (same settings schema). The log file is now `readout.log`.

A portable Windows 10/11 (64-bit) app that reads English text aloud. Copy text anywhere, press **Ctrl+Alt+R**, and it speaks. **Ctrl+Alt+X** reads the current selection, **Ctrl+Alt+P** pauses or resumes, and **Ctrl+Alt+S** stops.

No installer and no Python install. The program zip does not contain the speech models. The first launch downloads Phonon 31M and Kokoro-82M v1.0 fp32 into `models\` (progress on the tray tooltip, resume via `.part` files, SHA-256 checks). After that, speech works offline. You can also import files you already have from the Models menu.

Two engines. **Phonon 31M** is the default. **Kokoro 82M fp32** is there when you want its voices or a DirectML GPU.

## English

### Unzip and run

1. Unzip `ReadOut-1.3.1-win-x64.zip` to a normal folder, for example `C:\Tools\ReadOut`. Avoid a very long path.
2. Double-click `ReadOut.exe`.
3. A blue play-button icon appears in the notification area. The first launch downloads both models (about 400 MB). The tray tooltip shows the file and percent. `readout.log` records the same progress and any hash or network error. When one engine's files are verified, that engine can be used even if the other download is still going or has failed.
4. Copy English text, then press **Ctrl+Alt+R**.

Drop a PDF, DOCX, EPUB, TXT, or Markdown file onto `ReadOut.exe`, or use the tray item **Convert document to MP3...**. The tray action is two steps: the usual Open dialog (those file types, multi-select), then a folder picker for where to save. Drag-and-drop uses that same folder picker. Cancel either dialog and nothing is converted. The picker opens on the last folder you chose (`convert_output_dir` in `config.json`), or on the source file's folder the first time. Each document still becomes a `<file name> (audio)` folder inside the folder you picked, with one MP3 per chapter. From a command prompt: `ReadOut.exe convert --out D:\Audio chapter.pdf`. Without `--out`, the command uses the saved folder, or the source folder if you have not chosen one yet. A scanned PDF with no text layer is reported as `no extractable text (OCR not supported)`. **Cancel conversion** stops the job. Clipboard hotkeys stay available; if a conversion is using the voice model, reading waits for the current sentence to finish.

If Windows SmartScreen says the program is unrecognized, choose **More info** → **Run anyway**. The executable is unsigned. You can also double-click `ReadOut.vbs`, which starts the same program with no console window.

`ReadOut-debug.bat` opens a console and leaves it open. Use it when the tray icon never appears.

Settings, the log, and the models stay in this folder. You can move the folder to another PC. The only registry write is the optional **Start with Windows** item, under your own user account.

### Hotkeys

| Keys | Action |
| --- | --- |
| Ctrl+Alt+R | Read the clipboard. If speech is already playing, stop it. |
| Ctrl+Alt+X | Read current selection (sends Ctrl+C automatically and speaks). |
| Ctrl+Alt+P | Pause or resume playback. |
| Ctrl+Alt+S | Stop playback. |
| Ctrl+Alt+Left | Repeat the previous sentence while speaking. |
| Ctrl+Alt+Right | Skip to the next sentence while speaking. |

All four chords are in `config.json` (`hotkey_read`, `hotkey_selection`, `hotkey_pause`, `hotkey_stop`). Edit them, save, and start the program again. Examples: `ctrl+alt+r`, `ctrl+shift+f8`. If Windows reports that the chord is already registered, `readout.log` says so. Pick another chord.

Long clipboard text is split into sentences. The first sentence is spoken while later sentences are still being synthesized, so a long paste does not sit silent until the whole thing is ready. Playback stops at the next chunk after you hit the stop hotkey. Phonon also stops inside a sentence, because it streams audio frames.

About 30,000 characters is the cap for one press. The log notes when text is cut.

### Tray menu

- **Read clipboard**, **Pause / Resume**, **Stop**, and **Export clipboard to WAV...**
- **Engine:** Phonon 31M (default) or Kokoro 82M fp32 (switching frees the previous engine's memory)
- **Voice:** the list changes with the engine (loaded instantly without waiting for model weights). Phonon has the English catalog (US, UK, and character voices), default **Easton**. Kokoro has the 28 English v1.0 voices, default **af_heart** (grade A, the highest grade on the Kokoro voice card).
- **Speed:** 0.75×, 0.9×, 1×, 1.15×, 1.3×, 1.5×
- **Auto-read on copy:** when this is on, new clipboard text is spoken without the hotkey. The same text is not repeated. The hotkey still stops playback.
- **PDF / text cleanup:** on by default; rejoins PDF hyphenated words and wrapped lines, and strips bare URLs and numeric citations like `[1, 2]`.
- **Notifications on read:** off by default to avoid notification spam; tray icon color reflects state (blue = idle, green = speaking, amber = paused).
- **Start with Windows:** off by default. The checkmark is the current user's Run key (`HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run`, value `ReadOut`), not a setting in `config.json`. It stores the quoted path of this folder's `ReadOut.exe`. No administrator account is required. If the folder is moved and the old path is still registered, the next start rewrites the value to the exe in this folder. Turning the item off deletes the value. A second start (for example at login while ReadOut is already open) exits and leaves the first instance running.
- **Device:** the active Phonon device and the Kokoro provider. Kokoro can be forced to **auto**, **DirectML**, or **CPU**. The choice applies the next time Kokoro loads.
- **Files & logs:** quick shortcuts to open `exports/`, `config.json`, or `readout.log`.
- **Quit**

### How the device is chosen

The tray line and `readout.log` name the provider that is actually loaded.

**Phonon** uses the bundled `ptts` 0.8.1 wheel. That build reports only the CPU device (`available_devices() == ["cpu"]`). The shipped weights are the 8-bit GGUF (`q8_0`). The Phonon runtime runs those quantized weights on CPU; the official Windows build does not include CUDA, Vulkan, or DirectML. A CPU with AVX2 (x86-64-v3) is required, which is normal for Windows 10/11 64-bit PCs from the last decade. The log line looks like:

`Phonon 31M · q8_0 · CPU only in this ptts build · ptts 0.8.1`

**Kokoro** uses ONNX Runtime DirectML (`onnxruntime-directml` 1.24.4), which calls the DirectML library already in Windows 10/11. No CUDA toolkit and no vendor SDK is installed. DirectML covers NVIDIA, AMD, and Intel GPUs that Windows exposes. On startup the program asks ONNX Runtime for its providers:

- If `DmlExecutionProvider` is present and the setting is `auto` or `directml`, Kokoro opens a DirectML session and synthesizes one short warm-up line. On a Quadro P1000 that session opens, then the first real run fails inside ConvTranspose (`80070057`). The warm-up catches that. Kokoro retries with graph fusion disabled and, if that run also throws, rebuilds the session on CPU and writes the exception to `readout.log`. A failure in the middle of a later sentence does the same CPU switch and retries that sentence.
- If DirectML is missing, or the setting is `cpu`, Kokoro stays on `CPUExecutionProvider`.

The Linux test machine has the CPU build of ONNX Runtime only, so Kokoro reports CPU there. The Windows zip contains the DirectML build instead of the CPU-only `onnxruntime` package. Do not install both; they occupy the same Python module.

### Models, precision, and licenses

The zip does not contain these files. The first launch downloads them into `models\` and checks the SHA-256 values below. Phonon files are fetched before Kokoro. One failed file does not cancel the rest; the tray reports every failure, and **Re-download / repair** retries only missing or bad files. TLS stays on: the Windows certificate store via `truststore`, or the bundled `certifi` roots if that cannot load. The Models tray menu can also import a folder of files you copied by hand.

**Phonon 31M, default engine**

| | |
| --- | --- |
| File | `models/phonon/model.q8.gguf` |
| What it is | Phonon 31M English (about 31M parameters, plus the Mimi audio decoder). Official q8 GGUF. The loader reports quant `q8_0`. |
| Precision | 8-bit. This is the weight file the model card publishes for on-device use. An fp32 `model.safetensors` (102.8 MB) exists in the same repo and is not bundled: this portable runtime has no GPU backend, and the published listening tests describe the q8 checkpoint. |
| Size | 64,512,352 bytes (64.5 MB) |
| SHA-256 | `a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae` |
| URL | https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/model.q8.gguf |
| Revision | `92741c5b07d085ff840e26fea8ce43110b87852f` (the commit `ptts` 0.8.1 pins as its default model) |
| License | Apache-2.0 |
| Voices | 37 English embeddings from https://huggingface.co/gradium/phonon-voices at `da6c9ec0d47be8df5c87c730a3aa97187f3229c3`, also Apache-2.0. Default voice **Easton**. `models/phonon/voices.en.jsonl` is the English rows of that revision's `voices.jsonl` (12,934 bytes, SHA-256 `6156d80ef42d39e394ec02208a2663f292538d0301aa113310d374f828738522`), written only after the source file matches SHA-256 `874f34998ce581b94f2b8912aa015639f52b5fd62eba3ba11e1b64dcaed7d802`. |
| Why this one | The model card's English blind test ranks phonon-31m-en above Kokoro (Elo 2098 vs 2043). The same ordering is what the request cited from the Artificial Analysis voice board (1114 vs 1064). It streams 24 kHz audio while it generates, the Windows wheel is a single self-contained binary extension, and the whole engine fits in the zip with no extra installer. |

**Kokoro 82M v1.0, full precision, second engine**

| | |
| --- | --- |
| File | `models/kokoro/kokoro-v1.0.onnx` |
| What it is | ONNX export of Kokoro-82M **v1.0** (hexgrad, published 2025-01-27, weights id `496dba11`). This file is the **model-files-v1.1** export from kokoro-onnx (1 March 2025): float `speed`, a duration output, and the vocabulary stored in the graph. It is the English v1.0 model, not the later Chinese v1.1 checkpoint. |
| Precision | fp32. The release labels it "English, full precision". The fp16 file (spectral correlation 0.999) and the int8 file (0.916) were not used. |
| Size | 325,505,369 bytes (310.4 MB) |
| SHA-256 | `beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a` |
| URL | https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx |
| Weights license | Apache-2.0, same as https://huggingface.co/hexgrad/Kokoro-82M |
| Voices | `models/kokoro/voices-en.npz`, the 28 English styles (`af_*`, `am_*`, `bf_*`, `bm_*`) copied unchanged out of `voices-v1.0.bin` from that release. Archive SHA-256 `bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d`. Subset SHA-256 `4b4fa06e0f62b3418bc105cf4d43a611cc8c3a0aa4210c756778335de0fa20fd`. Default **af_heart**. |
| Why ONNX instead of the GGUF repo | https://huggingface.co/mmwillet2/Kokoro_GGUF is for TTS.cpp. That project does not support Windows (its own table marks Windows CPU, CUDA, and Vulkan as unavailable). ONNX Runtime DirectML is the path that runs on NVIDIA, AMD, and Intel GPUs without a CUDA install. |

Kokoro's phonemes come from the bundled **espeak-ng** (American or British English, chosen from the voice id), through `kokoro-onnx` and `phonemizer`. That is the offline frontend those packages ship. The original Kokoro training frontend is Misaki, which needs extra models that this folder does not include. If a word sounds off on Kokoro, try Phonon, which has its own English text normalization for numbers, times, and dates.

Both engines output mono 24 kHz audio. Speed `1` is each model's own pace. On Phonon, speeds away from 1 map to a small `duration_delta` clamped to ±0.5, which is the range the runtime recommends.

The 1.2.3 zip does not include sample recordings or model weights.

### Settings file

`config.json` sits next to `ReadOut.exe`:

```json
{
  "version": 1,
  "engine": "phonon",
  "voices": {"phonon": "Easton", "kokoro": "af_heart"},
  "speed": 1.0,
  "auto_read_on_copy": false,
  "hotkey_read": "ctrl+alt+r",
  "hotkey_stop": "ctrl+alt+s",
  "kokoro_provider": "auto",
  "convert_output_dir": ""
}
```

`engine` is `phonon` or `kokoro`. `kokoro_provider` is `auto`, `directml`, or `cpu`. `convert_output_dir` is the last folder chosen for MP3 files. Leave it empty until you pick one. A broken file is renamed to `config.json.bak` and a default file is written. Older KoloRead files that omit the newer keys still load.

### Troubleshooting

| What you see | What to do |
| --- | --- |
| SmartScreen blocks the exe | More info → Run anyway, or start `ReadOut.vbs`. |
| No tray icon, or a dialog that says the program exited | Open `readout.log` in this folder. The dialog also quotes the end of that log. `ReadOut-debug.bat` shows the same traceback in a console. |
| Hotkey does nothing | Another program owns that chord. Change it in `config.json` and restart. The log prints the Windows error code. |
| Clipboard read says it is empty | The clipboard is not Unicode text (for example a file copy). Select text and copy again. |
| Kokoro clicks, stalls, or sounds wrong on a GPU | Set `"kokoro_provider": "cpu"` and restart. DirectML support varies by driver. |
| Phonon will not load on a very old CPU | The wheel needs AVX2. Set `"engine": "kokoro"` in `config.json` before the next start. Kokoro's ONNX model does not use that Phonon wheel. |
| "Already running" | Use the existing tray icon, or quit it from that menu. |
| You want a second machine | Copy the whole folder. Nothing else is installed. |

The launcher sets `HF_HUB_OFFLINE=1` so the engine libraries do not download weights themselves. ReadOut downloads the pinned files in the Models section on first launch.

### Build the zip yourself

On a Linux machine with Python 3.10+, pip, and `x86_64-w64-mingw32-gcc` (`sudo apt install gcc-mingw-w64-x86-64`):

```bash
python3 build/build_windows.py
```

The script downloads the official Windows embeddable CPython 3.12 and Windows-only wheels (`pip download --platform win_amd64 --only-binary=:all:`), compiles `ReadOut.exe`, and writes `dist/ReadOut-1.3.1-win-x64.zip`. It does not put model files in the zip. Python downloads are cached under `.cache/`.

Linux checks:

```bash
python3 -m unittest discover -s tests -v
```

### What was verified without a Windows PC

Chapter splitting, text encoding, MP3 tagging, loading an older KoloRead `config.json`, and the Start-with-Windows path comparison were checked with the unit tests. The build checks that the zip contains the runtime and `ReadOut.exe` and does not contain model weights.

Not verified on a real Windows machine: the tray, the Run-key checkbox, global hotkeys, clipboard listening, drag-and-drop, winmm playback, SmartScreen, and DirectML. The Run key is written only on Windows (`winreg`). A second launch still stops at the existing single-instance mutex.

## 中文

ReadOut 以前叫 KoloRead。把旧版的 `config.json` 拷到 `ReadOut.exe` 旁边仍然能用（同一套字段）。日志文件改名为 `readout.log`。

便携的 Windows 10/11 64 位英文朗读程序。复制英文后按 **Ctrl+Alt+R** 朗读，**Ctrl+Alt+X** 朗读当前选中文字，**Ctrl+Alt+P** 暂停或继续，**Ctrl+Alt+S** 停止。

不需要安装包，也不需要安装 Python。压缩包里没有模型。第一次启动会把 Phonon 31M 和 Kokoro-82M v1.0 fp32 下载到 `models\`（托盘提示进度，`.part` 可断点续传，并核对 SHA-256）。下载完成后可以离线使用。也可以从托盘的 Models 菜单导入已有文件。

默认引擎是 **Phonon 31M**。需要 Kokoro 的英文音色或 DirectML 显卡时，改用 **Kokoro 82M fp32**。托盘里的 **Convert document to MP3...** 分两步：先是多选文件对话框（PDF、DOCX、TXT、MD），再选保存文件夹。把文件拖到 `ReadOut.exe` 上也会弹出同一个文件夹对话框。取消任一对话框都不会开始转换。对话框默认打开上次用过的文件夹（`config.json` 里的 `convert_output_dir`）；还没有选过时，打开源文件所在的文件夹。选中的文件夹里仍会生成 `<文件名> (audio)`，每个章节一个 MP3。命令行可以写 `ReadOut.exe convert --out D:\Audio chapter.pdf`。不写 `--out` 时使用已保存的文件夹，没有则用源文件所在文件夹。扫描版 PDF 没有文字层时会提示不支持 OCR。

托盘里的 **Start with Windows** 默认关闭。勾选状态来自当前用户的注册表运行项 `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`，值名 `ReadOut`，内容是本文件夹里 `ReadOut.exe` 的带引号路径，不写进 `config.json`，也不需要管理员。如果文件夹被搬走而旧路径还在，下次启动会把值改成现在的 exe。取消勾选会删掉这个值。登录时如果程序已经在运行，第二次启动会直接退出，不会开两个实例。

### 解压和运行

1. 把 `ReadOut-win-x64.zip` 解压到普通文件夹，例如 `C:\Tools\ReadOut`。路径不要太长。
2. 双击 `ReadOut.exe`。
3. 通知区域（系统托盘）会出现蓝色播放图标。第一次启动会加载 Phonon 权重，请稍等。同目录的 `readout.log` 会写明当前用的是 CPU 还是 DirectML。
4. 复制英文，按 **Ctrl+Alt+R**。

如果 SmartScreen 提示无法识别此应用，点 **更多信息** → **仍要运行**。这个 exe 没有数字签名。也可以双击 `ReadOut.vbs`，同样没有黑窗口。

打不开托盘时，运行 `ReadOut-debug.bat`，看控制台和 `readout.log`。

程序不写注册表，也不写 AppData。配置、日志和模型都在这个文件夹里。整个文件夹拷到另一台电脑就能用。

### 快捷键

| 按键 | 作用 |
| --- | --- |
| Ctrl+Alt+R | 朗读剪贴板。如果正在朗读，则停止。 |
| Ctrl+Alt+X | 划词即读（自动复制当前选中文字并朗读）。 |
| Ctrl+Alt+P | 暂停 / 继续播放。 |
| Ctrl+Alt+S | 停止播放。 |
| Ctrl+Alt+Left | 朗读中重读上一句。 |
| Ctrl+Alt+Right | 朗读中跳到下一句。 |

快捷键写在旁边的 `config.json` 里（`hotkey_read`、`hotkey_selection`、`hotkey_pause`、`hotkey_stop`）。改完保存，重新打开程序。例如 `ctrl+shift+f8`。如果这个组合已经被别的软件占用，日志里会有 Windows 错误码，换一组即可。

长文本会按句子切开。第一句先读出来，后面的句子还在合成，所以长文不会一直沉默。停止键会在下一块音频处停下。Phonon 在句子内部也会停，因为它是边生成边出声。

一次最多朗读大约 3 万个字符，超出部分会在日志里说明。

### 托盘菜单

- **Read clipboard** / **Pause / Resume** / **Stop** / **Export clipboard to WAV...**：朗读剪贴板 / 暂停继续 / 停止 / 导出当前剪贴板为 WAV 音频
- **Engine：** Phonon 31M（默认）或 Kokoro 82M fp32（切换引擎时自动释放旧模型内存）
- **Voice：** 随引擎变化（无需加载模型即可秒开列表）。Phonon 是英文音色（美式、英式和角色音），默认 **Easton**。Kokoro 是 v1.0 的 28 个英文音色，默认 **af_heart**（音色表里的最高档 A）。
- **Speed：** 0.75×、0.9×、1×、1.15×、1.3×、1.5×
- **Auto-read on copy：** 打开后，新复制的文字会自动朗读，不必按快捷键。同一段文字不会重复读。快捷键仍然可以停止。
- **PDF / text cleanup：** 默认开启；自动合并 PDF 硬换行、修复连字符断词，并过滤裸 URL 与 `[1, 2]` 类参考文献编号。
- **Notifications on read：** 默认关闭以减少通知栏刷屏；托盘图标颜色会实时反映状态（蓝=空闲，绿=朗读中，橙=已暂停）。
- **Device：** 显示 Phonon 的设备和 Kokoro 的执行提供者。Kokoro 可以强制 **auto**、**DirectML** 或 **CPU**，下次加载 Kokoro 时生效。
- **Files & logs：** 快速打开 `exports/` 导出目录、`config.json` 或 `readout.log`。
- **Quit：** 退出

### 显卡怎么选

托盘里的 Device 和 `readout.log` 写的是真正加载到的提供者。

**Phonon** 用的是自带的 `ptts` 0.8.1。这个 Windows 版本只提供 CPU（`available_devices()` 只有 `cpu`）。权重是 8 位 GGUF（`q8_0`）。官方说明里，这种量化权重在该运行时上走 CPU，预编译的 Windows 包不带 CUDA、Vulkan 或 DirectML。CPU 需要 AVX2（x86-64-v3），近十年的 64 位 Windows 10/11 电脑一般都有。日志类似：

`Phonon 31M · q8_0 · CPU only in this ptts build · ptts 0.8.1`

**Kokoro** 用 ONNX Runtime DirectML（`onnxruntime-directml` 1.24.4）。它调用 Windows 10/11 自带的 DirectML，不用单独安装 CUDA。NVIDIA、AMD、Intel 显卡只要系统能枚举出来，就可以试。程序启动时查询可用提供者：

- 有 `DmlExecutionProvider`，并且设置为 `auto` 或 `directml` 时，Kokoro 会先打开 DirectML 会话，再用一句很短的话做热身。在 Quadro P1000 上会话能打开，但第一次真正计算会在 ConvTranspose 上报错（`80070057`）。热身会抓住这个错误：先关掉图融合再试一次，仍然失败就把会话换成 CPU，并把异常写进 `readout.log`。朗读过程中如果 DirectML 再失败，同样会换成 CPU 并重试当前这句。
- 没有 DirectML，或设置成 `cpu`，则只用 `CPUExecutionProvider`。

这台用来打包的 Linux 机器只有 CPU 版 ONNX Runtime，所以这里测到的 Kokoro 是 CPU。Windows 压缩包里放的是 DirectML 版，没有同时放入 CPU 版 `onnxruntime`（两个包不能并存，它们都叫 `onnxruntime`）。

### 模型、精度和许可证

下面的 SHA-256 是压缩包里那个文件的校验值。

**Phonon 31M（默认）**

- 文件：`models/phonon/model.q8.gguf`
- 内容：Phonon 31M 英文（约 3100 万参数，另加 Mimi 音频解码器）。官方 q8 GGUF，加载后量化名是 `q8_0`。
- 精度：8 位。这是模型卡公布的设备端权重。同仓库还有 fp32 的 `model.safetensors`（102.8 MB），没有打进压缩包：这个便携运行时没有 GPU 后端，公开听测对应的也是 q8 检查点。
- 大小：64,512,352 字节（64.5 MB）
- SHA-256：`a7d9aad2cd6dc66473f24a08bc6d2939030ef4d751ef82349361fbef3272dbae`
- 地址：https://huggingface.co/gradium/phonon-31m-en/resolve/92741c5b07d085ff840e26fea8ce43110b87852f/model.q8.gguf
- 修订：`92741c5b07d085ff840e26fea8ce43110b87852f`（`ptts` 0.8.1 默认模型锁定的提交）
- 许可证：Apache-2.0
- 音色：37 个英文音色，来自 https://huggingface.co/gradium/phonon-voices ，修订 `da6c9ec0d47be8df5c87c730a3aa97187f3229c3`，同样是 Apache-2.0。默认 **Easton**。
- 为什么用它：模型卡的英文盲测里，phonon-31m-en 高于 Kokoro（Elo 2098 对 2043）。需求里提到的 Artificial Analysis 语音榜也是 Phonon 更高（1114 对 1064）。它边生成边出 24 kHz 音频，Windows wheel 是一个自带的扩展模块，整个引擎可以放进一个免安装目录。

**Kokoro 82M v1.0（全精度，第二引擎）**

- 文件：`models/kokoro/kokoro-v1.0.onnx`
- 内容：Kokoro-82M **v1.0** 的 ONNX（hexgrad，2025-01-27 发布，权重标识 `496dba11`）。采用的是 kokoro-onnx **model-files-v1.1** 导出（2025-03-01）：`speed` 为浮点，带时长输出，词表写在图里。这是英文 v1.0，不是后来的中文 v1.1 模型。
- 精度：fp32。发布说明写的是 English, full precision。没有用 fp16（频谱相关 0.999）或 int8（0.916）。
- 大小：325,505,369 字节（310.4 MB）
- SHA-256：`beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a`
- 地址：https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
- 权重许可证：Apache-2.0，与 https://huggingface.co/hexgrad/Kokoro-82M 相同
- 音色：`models/kokoro/voices-en.npz`，从同一发布的 `voices-v1.0.bin` 原样抽出的 28 个英文风格向量（`af_*`、`am_*`、`bf_*`、`bm_*`）。完整包 SHA-256 `bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d`。子集 SHA-256 `4b4fa06e0f62b3418bc105cf4d43a611cc8c3a0aa4210c756778335de0fa20fd`。默认 **af_heart**。
- 为什么不用用户最初指出的 GGUF：https://huggingface.co/mmwillet2/Kokoro_GGUF 是给 TTS.cpp 用的。TTS.cpp 自己的支持表里，Windows 的 CPU、CUDA、Vulkan 都不可用。ONNX Runtime DirectML 才能在不装 CUDA 的情况下覆盖 NVIDIA、AMD 和 Intel。

Kokoro 的音素来自打包进去的 **espeak-ng**（按音色 id 选美式或英式英语），经 `kokoro-onnx` 和 `phonemizer`。这是这两个包自带的离线前端。Kokoro 训练时用的是 Misaki，那个前端还要额外模型，这个文件夹里没有。如果某个词 Kokoro 读得别扭，可以改用 Phonon。Phonon 自己会把数字、时间和日期读成英文。

两个引擎都是单声道 24 kHz。速度 `1` 是各自的默认语速。Phonon 上偏离 1 的速度会换成一个限制在 ±0.5 以内的 `duration_delta`，这是运行时建议的范围。

1.2.3 的压缩包里不附带示例录音，也不附带模型权重。

### 配置文件

`config.json` 和 `ReadOut.exe` 在同一层：

```json
{
  "version": 1,
  "engine": "phonon",
  "voices": {"phonon": "Easton", "kokoro": "af_heart"},
  "speed": 1.0,
  "auto_read_on_copy": false,
  "hotkey_read": "ctrl+alt+r",
  "hotkey_stop": "ctrl+alt+s",
  "kokoro_provider": "auto",
  "convert_output_dir": ""
}
```

`engine` 取 `phonon` 或 `kokoro`。`kokoro_provider` 取 `auto`、`directml` 或 `cpu`。`convert_output_dir` 是上次选择的 MP3 保存文件夹，还没选过时留空。配置文件损坏时，旧文件会改名为 `config.json.bak`，并写出一份默认配置。缺少新字段的旧 KoloRead 配置仍然可以读取。

### 故障排除

| 现象 | 处理 |
| --- | --- |
| SmartScreen 拦截 | 更多信息 → 仍要运行，或改用 `ReadOut.vbs`。 |
| 没有托盘图标，或弹出“已退出” | 看同目录的 `readout.log`。错误对话框也会带上日志末尾。`ReadOut-debug.bat` 会在控制台里显示同一段追踪。 |
| 快捷键没反应 | 组合键被占用。改 `config.json` 后重启。日志里有错误码。 |
| 提示剪贴板是空的 | 剪贴板不是文字（例如复制了文件）。重新选择文字再复制。 |
| Kokoro 在显卡上卡顿或发声不对 | 把 `"kokoro_provider"` 设为 `"cpu"` 后重启。DirectML 和驱动有关。 |
| 很老的 CPU 上 Phonon 无法加载 | 这个 wheel 需要 AVX2。先把 `"engine"` 改成 `"kokoro"` 再启动。Kokoro 不依赖 Phonon 的 wheel。 |
| 提示已经在运行 | 用现有托盘图标，或从菜单退出。 |
| 换一台电脑 | 复制整个文件夹即可。 |

启动器会设置 `HF_HUB_OFFLINE=1`，引擎库不会自己下载权重。首次启动时由 ReadOut 按上面的地址下载并校验。

### 自己重新打包

在装有 Python 3.10+、pip 和 `x86_64-w64-mingw32-gcc` 的 Linux 上（Debian/Ubuntu：`sudo apt install gcc-mingw-w64-x86-64`）：

```bash
python3 build/build_windows.py
```

脚本会下载 Windows 官方嵌入式 CPython 3.12 和仅限 Windows 的 wheel，编译 `ReadOut.exe`，并写出 `dist/ReadOut-1.3.1-win-x64.zip`。压缩包里没有模型文件。

在 Linux 上检查：

```bash
python3 -m unittest discover -s tests -v
```

### 没有在真实 Windows 上验证的部分

已在 Linux 上用单元测试检查：章节切分、文本编码、MP3 标签、旧版 KoloRead 的 `config.json`，以及“开机启动”路径比较。构建脚本会确认压缩包里有运行时和 `ReadOut.exe`，并且没有模型权重。

没有在真实 Windows 上验证：托盘、注册表开机启动勾选、全局热键、剪贴板监听、拖放、winmm 播放、SmartScreen 和 DirectML。运行项只在 Windows 上写入。第二次启动仍会被已有的单实例互斥量挡住。

没有在真实 Windows 或真实显卡上验证：托盘点击、全局热键、剪贴板监听、winmm 播放、SmartScreen，以及 NVIDIA / AMD / Intel 上的 DirectML。程序会按提供者列表选择 DirectML，会话创建失败则退回 CPU，但这条退回路径没有在显卡上跑过。
