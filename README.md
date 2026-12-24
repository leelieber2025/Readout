# ReadOut

A portable Windows 10/11 (64-bit) offline English text-to-speech tray app and document-to-MP3 converter. No installer and no Python installation required.

- **Two offline engines**: **Phonon 31M** (default, fast CPU streaming) and **Kokoro-82M v1.0 fp32** (28 English voices, DirectML GPU or CPU with automatic speed benchmark).
- **Document to MP3**: convert **PDF, DOCX, EPUB, TXT, and Markdown** into chapter MP3s (with `.m3u8` playlist) or a single merged MP3.
- **Portable**: config (`config.json`), models (`models/`), and logs (`readout.log`) all stay in the program folder.

---

## Quick Start

1. Download and unzip `ReadOut-1.5.0-win-x64.zip` to a short folder path (for example `C:\Tools\ReadOut`).
2. Double-click `ReadOut.exe` (or `ReadOut.vbs` if Windows SmartScreen prompts).
3. On first launch, ReadOut downloads and verifies the default Phonon 31M model (~75 MB) into `models/`. Progress appears on the tray icon tooltip and in `readout.log`. Switching to Kokoro 82M downloads its weights (~354 MB) on demand. After download, both engines work fully offline.
4. Copy any English text and press **Ctrl+Alt+R** to listen.

If the tray icon does not appear, run `ReadOut-debug.bat` to view console output and `readout.log`.

---

## Hotkeys

| Keys | Action |
| --- | --- |
| `Ctrl+Alt+R` | Read clipboard (press again to stop) |
| `Ctrl+Alt+X` | Read current selection (copies automatically) |
| `Ctrl+Alt+P` | Pause / Resume |
| `Ctrl+Alt+S` | Stop |
| `Ctrl+Alt+Left` | Repeat previous sentence |
| `Ctrl+Alt+Right` | Skip to next sentence |

All hotkeys can be customized in `config.json` (`hotkey_read`, `hotkey_selection`, `hotkey_pause`, `hotkey_stop`, `hotkey_prev`, `hotkey_next`), then restart ReadOut. Set one to `""` to turn it off.

Reading a selection puts your earlier clipboard content back afterwards (text, HTML, RTF, images, and file lists).

---

## Convert Documents to MP3

Supported formats: **PDF**, **DOCX**, **EPUB**, **TXT**, **Markdown**.

- **From tray**: right-click the tray icon → **Convert document to MP3...** → pick one or more files → pick the output folder.
- **Drag and drop**: drag files directly onto `ReadOut.exe` and choose the output folder.
- **Command line**: `ReadOut.exe convert --out D:\Audio book.epub chapter.pdf`

  Optional flags, for that run only: `--engine phonon|kokoro|kitten|phonon13|phonon40`, `--voice NAME`, `--speed 0.5`–`2.0`, `--merge` / `--no-merge`.

Each document is written into `<file name> (audio)` inside your chosen folder (unique folder names are assigned automatically if batch filenames collide). Enable **Merge chapters into one MP3** in the tray menu to output a single MP3 instead of one per chapter. The merged file has chapter marks for players that support them. Scanned PDFs without a text layer are reported as `no extractable text (OCR not supported)`.

Cancelling a conversion that would replace an existing folder leaves that folder and its playlist unchanged. Chapters finished before the cancel are written next to it, in a folder whose name ends with `(partial)`.

If a conversion is cancelled or a chapter fails, the finished chapters are saved. Convert the same document again to the same folder, with the same engine, voice, and speed, and only the missing chapters are synthesized. An unfinished merge is saved as separate chapters and joined when the rest is done. Converting a document that already finished renders it again.

---

## Tray Menu

- **Playback**: Read clipboard, Pause / Resume, Previous / Next sentence, Repeat (loop until Stop), Stop, Export clipboard to WAV.
- **Documents**: Convert document to MP3..., live conversion progress, Cancel conversion, Merge chapters into one MP3.
- **Voice & Engine**: switch between **Phonon 31M** (default voice `Easton`), **Kokoro 82M** (default voice `af_heart`), **Kitten TTS 2 Mini** (int8 ONNX, default voice `eleanor`, 11 English voices), and optional **Phonon 13.3M** / **Phonon 40M** (CC BY-NC 4.0, never downloaded automatically — ReadOut prompts with license and Hugging Face token / local import instructions when selected), and adjust speed (`0.5×` – `1.5×`; Phonon does not go beyond `1.5×`).
- **Options**: Auto-read on copy (off by default; the clipboard is not monitored while it is off, and content that password managers mark as private is skipped), PDF / text cleanup (rejoins hyphenated lines, strips URLs, citations, and repeating PDF headers/footers), Notifications on read, Start with Windows (`HKCU\...\Run`, no admin needed). Markup such as `**bold**`, links, and tables is removed only from Markdown files. Clipboard text, PDF, and plain text keep characters such as `|` and `>`.
- **Models & Device**: check/repair the current engine, or import local model files. Repair does not download the other engine. Choose the Kokoro device (`auto` benchmarks DirectML vs CPU once and picks the faster backend, or force `directml` / `cpu`). Switching engines while a download is in progress queues that engine and starts it when the current download finishes.
- **Files & logs**: quick shortcuts to the last MP3 folder, `exports/`, `config.json`, and `readout.log`.

---

## Speed

The **Speed** setting in the tray menu and in `config.json` is shared across engines, but the underlying pace control differs by engine.

- **Kokoro** and **Kitten TTS 2 Mini** support native speaking-rate multipliers (`0.5` is roughly half speed, `2.0` is roughly double speed).
- **Phonon** (31M, 13.3M, and 40M) does not have a true rate multiplier. It uses the model's native `duration_delta` condition (clamped to `±0.5`), which adjusts pace more gently. For example, `0.5` slows speech by roughly 15–20% rather than halving the speed, which many listeners find close to a comfortable everyday reading pace.

If you want a genuinely slow speaking rate (for example true `0.5×`–`0.7×`) without artifacts, switch to **Kokoro** or **Kitten TTS 2 Mini**.

---

## Troubleshooting

| Issue | Fix |
| --- | --- |
| SmartScreen warning | Click **More info → Run anyway**, or launch via `ReadOut.vbs`. |
| No tray icon / crash dialog | Open `readout.log` or run `ReadOut-debug.bat`. |
| Hotkey does nothing | Another app owns that shortcut; change it in `config.json` and restart. |
| Kokoro issues on GPU | Set `"kokoro_provider": "cpu"` in `config.json` (or via **Device** menu) and restart. |
| Phonon fails on an old CPU | Phonon requires AVX2; switch `"engine"` to `"kokoro"` in `config.json`. |

---

## Build & Test from Source

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Build Windows portable zip on Linux (requires Python 3.10+, packaging, gcc-mingw-w64-x86-64)
python3 build/build_windows.py
```

Models are licensed under **Apache-2.0** (Phonon 31M from `gradium/phonon-31m-en`, Kokoro-82M v1.0 from `hexgrad/Kokoro-82M`, Kitten TTS 2 Mini from `KittenML/kitten-tts-2-mini`). Optional Phonon 13.3M and 40M weights are licensed under **CC BY-NC 4.0** (non-commercial, gated on Hugging Face) and are never downloaded automatically. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributors

- [happyman88](https://github.com/happyman88)

---

## 中文说明

ReadOut 是一款免安装的 Windows 10/11（64 位）离线英文朗读与文档转 MP3 便携工具。配置、模型与日志全部保存在程序目录内，拷贝文件夹即可迁移。

### 快速开始

1. 解压 `ReadOut-1.5.0-win-x64.zip` 到较短路径（如 `C:\Tools\ReadOut`）。
2. 双击 `ReadOut.exe`（若 SmartScreen 拦截，点「更多信息 → 仍要运行」或双击 `ReadOut.vbs`）。
3. 首次启动会自动下载并校验默认的 Phonon 31M 模型（约 75 MB）到 `models/`，托盘提示进度；切换到 Kokoro 82M 时会按需下载其模型（约 354 MB）。下载完成后均可完全离线使用。
4. 复制英文文本后按 **Ctrl+Alt+R** 即可朗读。如遇启动异常，运行 `ReadOut-debug.bat` 查看日志 `readout.log`。

### 快捷键

| 快捷键 | 功能 |
| --- | --- |
| `Ctrl+Alt+R` | 朗读剪贴板（朗读中再按停止） |
| `Ctrl+Alt+X` | 划词朗读（自动复制选中文本） |
| `Ctrl+Alt+P` | 暂停 / 继续 |
| `Ctrl+Alt+S` | 停止 |
| `Ctrl+Alt+Left` | 重读上一句 |
| `Ctrl+Alt+Right` | 跳到下一句 |

可在 `config.json` 中修改快捷键并重启生效，设为 `""` 可关闭该快捷键。划词朗读后会恢复原来的剪贴板内容。朗读速度可选 `0.5×` – `1.5×`。托盘 **Repeat** 会循环朗读当前文本，直到按 Stop。

### 文档转 MP3

支持 **PDF、DOCX、EPUB、TXT、Markdown**：
- **托盘菜单**：右键托盘图标 → **Convert document to MP3...** → 选文件 → 选保存目录。
- **拖放**：直接把文件拖到 `ReadOut.exe` 上并选择保存目录。
- **命令行**：`ReadOut.exe convert --out D:\Audio book.epub chapter.pdf`，可加 `--engine`、`--voice`、`--speed`、`--merge` / `--no-merge`，只对本次有效

默认按章节生成 MP3 与 `playlist.m3u8` 播放列表；在托盘勾选 **Merge chapters into one MP3** 可合并为单个带章节标记的 MP3。扫描版无文字层 PDF 会提示不支持 OCR。

若重新转换时取消，已有目录和播放列表保持原样；取消前已完成的章节写到旁边名称以 `(partial)` 结尾的目录。取消或某章失败后，用相同的引擎、音色和语速再次转换到同一位置，只会补转缺少的章节。**Re-download / repair** 只检查当前引擎。Markdown 的强调、链接和表格只在 `.md` 文件里清理；剪贴板、PDF 和纯文本会保留 `|`、`>` 等字符。下载过程中切换引擎会排队，当前下载结束后再下载新引擎。

### 引擎与显卡

- **Phonon 31M**（默认，CPU 流式生成，延迟最低，需 AVX2）。
- **Kokoro 82M fp32**（28 个英美音色；`auto` 模式首次加载会自动对比 DirectML 与 CPU 速度并选用更快后端，也可在 **Device** 菜单手动指定 DirectML 或 CPU）。
- **Kitten TTS 2 Mini (int8)**（82.7 MB int8 ONNX，纯 ONNX Runtime CPU 推理，11 个英文音色，Apache-2.0，切换时按需下载）。
- **Phonon 13.3M / Phonon 40M**（可选，CC BY-NC 4.0 非商用且 Hugging Face 需同意协议；不会自动下载，选择后会弹出协议与下载/导入提示，可在同意协议后设置 `HF_TOKEN` 下载或手动下载后通过 **Import model files from folder...** 导入）。

### 朗读速度

托盘菜单和 `config.json` 里的 **Speed** 对各引擎共用，但底层控速方式不同。

- **Kokoro** 和 **Kitten TTS 2 Mini** 使用原生语速倍率：`0.5` 大约是半速，`2.0` 大约是两倍速。
- **Phonon**（31M、13.3M、40M）没有真正的倍率控制，而是使用模型自带的 `duration_delta` 条件（限制在 `±0.5`），调速更温和。例如 `0.5` 大约只放慢 15–20%，而不是减半，很多人觉得这接近日常舒适的朗读速度。

如果需要真正的慢速（例如真正的 `0.5×`–`0.7×`）且不想出现伪影，建议改用 **Kokoro** 或 **Kitten TTS 2 Mini**。

### 贡献者

- [happyman88](https://github.com/happyman88)
