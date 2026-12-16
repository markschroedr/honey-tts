# Honey TTS

**Experimental v1 · Unofficial fork.** This project is not affiliated with or endorsed by Cloudy.

**Quality in v1:** Some takes sound worse than the original Caramel-2. In single-take mode, Honey TTS garbled “I had to guess” in **Coffee** and changed voices in **The old piano**. Best-of-four can help, but it can still pick a flawed take.

Honey TTS is an English text-to-speech fork of [Caramel-2](https://github.com/naklecha/caramel-2) by [Cloudy](https://cloudy.so) and [@naklecha](https://github.com/naklecha). It runs locally on Apple Silicon with MLX. Two voices, six tones, 48 kHz WAV output.

Honey TTS uses a modified version of Cloudy’s Caramel-2 decoder. We trained it to make **six guided jumps instead of fifteen** per 160 ms of speech. The transformer weights use 8-bit quantization. The vocoder decodes short chunks to reduce peak memory.

## Compare the two models

Each file plays **Caramel-2 first, Honey TTS second**, with 450 ms of silence between them. Both models used the same text, voice, tone, seed and number of takes.

- **Best of four (default):** We revisited three prompts with noticeable single-take issues. Each model generated four candidates and picked one automatically. We kept both picks without substituting a better take by ear.
- **Single take (fast):** All eight recordings from the speed benchmark, with selection off. Changing the batch size changes the recordings even at the same seed.

| Prompt | Voice | Tone | Seed | Best of four | Single take |
| --- | --- | --- | ---: | --- | --- |
| Last train | female | normal | 19 | [Play pair](comparisons/best-of-4/train.wav) | [Play pair](comparisons/train.wav) |
| The old piano | male | thinking | 42 | [Play pair](comparisons/best-of-4/piano.wav) | [Play pair](comparisons/piano.wav) |
| Eclipse | female | excited | 27 | — | [Play pair](comparisons/moon.wav) |
| Wrong file | male | normal | 333 | — | [Play pair](comparisons/debug.wav) |
| The lighthouse | female | serious | 55 | — | [Play pair](comparisons/lighthouse.wav) |
| Coffee | male | happy | 76 | [Play pair](comparisons/best-of-4/coffee.wav) | [Play pair](comparisons/coffee.wav) |
| Memory | female | thinking | 127 | — | [Play pair](comparisons/memory.wav) |
| Orbit | male | serious | 928 | — | [Play pair](comparisons/orbit.wav) |

These examples show what can go wrong, not how often. Listen before using a take. If the voice shifts or a word sounds wrong, try another seed.

**Selection is optional.** Use `--best-of 1` for speed or `--best-of 4` for automatic selection. Neither guarantees a clean read. A separate on-demand retry prototype missed both Coffee and Piano, so we left it out of v1.

## Run on a Mac

Use an Apple Silicon Mac with [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/). Download [Honey TTS weights and samples](https://huggingface.co/markshugging/honey-tts), not the original Caramel-2 checkpoint. The first setup needs a connection; generation runs offline.

```bash
git clone https://github.com/markschroedr/honey-tts.git
cd honey-tts
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/hf download markshugging/honey-tts \
  config.json tokenizer.json model.safetensors voices.safetensors vocoder.safetensors SHA256SUMS \
  --local-dir weights
(cd weights && shasum -a 256 -c SHA256SUMS)
.venv/bin/python caramel.py --best-of 1 --voice caramel-2-male --seed 333 -o debug.wav \
  "I spent three hours looking for a bug in the code. Turns out I was running the wrong file."
```

Open `generations/debug.wav`. For the local web UI, run `.venv/bin/python web.py` and visit [127.0.0.1:7860](http://127.0.0.1:7860).

- **Selection:** `--best-of 4` (default) ranks four candidates using Cloudy’s acoustic score. Use `--best-of 1` for the fastest output without selection.
- **Voice:** `caramel-2-female` (default) or `caramel-2-male`. Change `--seed` for another delivery.
- **Tone:** `normal`, `thinking`, `happy`, `excited`, `serious`, `shout`. Try `--tone thinking`.
- **Pauses:** insert `<p:200>`, `<p:500>` or `<p:900>` inside quoted text. Durations are approximate.
- **Sampler:** the checkpoint fixes the guidance schedule and step count. The original `--steps` and `--schedule` switches do not apply.

For repeated calls, load the weights once:

```python
from caramel import CaramelEngine

engine = CaramelEngine()
path, seconds, elapsed = engine.generate("Where did we leave the keys?", best_of=1)
# Or consume raw mono float32 chunks at 48 kHz, without ranking or mastering.
for chunk in engine.stream("The next train leaves in five minutes."):
    print(chunk.shape)
```

## Speed on a 16 GB M4 MacBook Air

| Eight prompts, one take each | Caramel-2 | Honey TTS v1 |
| --- | ---: | ---: |
| Generated speech | 51.52 s | 53.12 s |
| Time to generate | 63.18 s | 24.72 s |
| Seconds per second of speech | 1.226 | 0.465 |
| Peak MLX allocation | 4.77 GB | 1.76 GB |

That's **2.6× the audio throughput** on this small run. Same text, voice, tone and seed per pair; MLX 0.32.5, warm models, WAV writing included. Peak MLX allocation is not total system memory. This measures single takes, not the default four-take mode.


[Prompts, seeds and raw results](benchmark.json) · [Training recipe and code](training/README.md) · [Original demo](https://cloudy.so/caramel)

## Credits and license

- [Caramel-2](https://huggingface.co/naklecha/caramel-2) by Cloudy Softwares Inc., distilled from [VoxCPM2](https://github.com/OpenBMB/VoxCPM) by OpenBMB.
- Training prompts: English text from [Emilia-YODAS](https://huggingface.co/datasets/amphion/Emilia-Dataset) by Amphion, via a [CSV mirror](https://huggingface.co/datasets/Vyvo-Research/emilia-yodas-en-csv). Amphion lists the Emilia-YODAS subset as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the mirror does not independently state a license. Selected and tokenized text only; no dataset recordings or transcripts included.
- Mark Schröder: direction and listening. Claude Opus 5.5 (Anthropic) and GPT-6.3 Astra (OpenAI): engineering and evaluation. Astra also screened audio blind.
- Modified decoder weights, quantization, configuration, inference code and local UI. Apache 2.0. Retain [LICENSE](LICENSE), [NOTICE](NOTICE) and credit to [Cloudy](https://cloudy.so).
