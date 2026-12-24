# Third-party notices

ReadOut's own source is under the Apache License 2.0 (see `LICENSE`). The portable zip also contains other people's work. Their licenses stay attached to those pieces.

## Speech models

| Piece | Source | License |
| --- | --- | --- |
| Phonon 31M English weights (`model.q8.gguf`), tokenizer, and default voice | https://huggingface.co/gradium/phonon-31m-en at revision `92741c5b07d085ff840e26fea8ce43110b87852f` | Apache-2.0 (model-card `license: apache-2.0`). The pinned revision has no separate LICENSE file; the card and README state Apache-2.0. |
| Phonon English voice embeddings (37 files) | https://huggingface.co/gradium/phonon-voices at revision `da6c9ec0d47be8df5c87c730a3aa97187f3229c3` | Apache-2.0 |
| Kokoro-82M v1.0 weights, ONNX export `kokoro-v1.0.onnx` | Official weights: https://huggingface.co/hexgrad/Kokoro-82M (v1.0, 2025-01-27). ONNX graph: https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx | Apache-2.0 |
| Kokoro English voice styles in `voices-en.npz` | Extracted, unmodified, from `voices-v1.0.bin` in that same release. The full archive also contains non-English voices; those are not in this zip. Some non-English Kokoro voices are CC-BY (see hexgrad `VOICES.md`). The 28 English voices shipped here are part of the Apache-2.0 v1.0 release. | Apache-2.0 |
| Kitten TTS 2 Mini int8 ONNX weights (`kitten_tts_2_mini.onnx`), English voices (`voices_en.npz`), `vocab.json`, and `config.json` | https://huggingface.co/KittenML/kitten-tts-2-mini at revision `8e89ae2a718ee4bb893c67d67657e520e6112faf` | Apache-2.0 |
| Optional Phonon 13.3M and Phonon 40M English weights (`model.q8.gguf`, tokenizer, default voice) | https://huggingface.co/gradium/phonon-13.3m-en and https://huggingface.co/gradium/phonon-40m-en (gated; never downloaded automatically) | CC BY-NC 4.0 (non-commercial use only) |

## Runtimes and libraries

| Piece | License |
| --- | --- |
| `ptts` 0.8.1 (Phonon inference, Rust extension) | MIT OR Apache-2.0, as stated on the Phonon model card. Repository: https://github.com/gradium-ai/xn-ptts |
| `kokoro-onnx` 0.6.1 | MIT. Repository: https://github.com/thewh1teagle/kokoro-onnx |
| `kitten-text-processing` 0.1.0 | Apache-2.0 AND MIT (dependency-free text normalizer for Kitten TTS 2 Mini; only English data is bundled). Repository: https://github.com/KittenML/kitten-text-processing |
| `onnxruntime-directml` 1.24.4 | MIT |
| `onnx` 1.23.2 and `ml_dtypes` 0.7.0 | Apache-2.0. Used only to rewrite the three DirectML-incompatible Kokoro ConvTranspose nodes into an equivalent graph. |
| `numpy`, `pillow`, `pystray`, `attrs`, `joblib`, `typing-extensions` | Their own licenses, shipped inside each wheel's dist-info |
| `phonemizer` 3.6.0 | GPL-3.0-or-later. Used only to turn Kokoro text into phonemes. Source: https://github.com/bootphon/phonemizer |
| espeak-ng shared library and data inside `espeakng-loader` 0.2.4 | GPL-3.0-or-later. Source: https://github.com/espeak-ng/espeak-ng |
| CPython 3.12 Windows embeddable distribution | PSF License. https://docs.python.org/3/license.html |
| `truststore` | MIT. Uses the operating-system certificate verifier so the embeddable Python build can validate `github.com`. https://github.com/sethmlarson/truststore |
| `certifi` (Mozilla CA bundle) | MPL-2.0. Fallback trust store when `truststore` cannot be loaded. https://github.com/certifi/python-certifi |
| `pypdfium2` (PDFium text extraction) | Apache-2.0 or BSD, as shipped in the wheel |
| `python-docx` and `lxml` | MIT (`python-docx`); BSD (`lxml`) |
| `lameenc` (LAME MP3 encoder) | GPL-2.0-or-later for LAME; the wheel license is included in its dist-info |

Speech models are not inside the program zip. ReadOut downloads them on first launch from the URLs in the table above.

`phonemizer` and espeak-ng are GPL-3.0. They are loaded only by the Kokoro engine. The Phonon engine does not use them. A copy of the GPL is inside the phonemizer package metadata in `runtime/Lib/site-packages`. espeak-ng source corresponding to the build bundled by `espeakng-loader` 0.2.4 is published by that project; ReadOut does not modify it.

Phonon text normalization (numbers, times, dates) is inside the `ptts` wheel. It does not download data at runtime.
