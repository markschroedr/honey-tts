# Honey TTS

On my M4 MacBook Air, [Caramel-2](https://cloudy.so/caramel) took 1.23 seconds to generate one second of speech. I got that down to **0.47 seconds** with Honey TTS, my experimental fork of the English text-to-speech model by [@naklecha](https://github.com/naklecha) and [Cloudy](https://cloudy.so).

That’s **2.6× faster** with **63% less peak MLX memory** (4.77 GB down to 1.76 GB). I [tested eight prompts](benchmark.json) on the 16 GB Air. I timed one take per prompt after loading each model.

Caramel-2’s flow decoder runs 15 steps for every 160 ms of speech. Using Caramel-2’s own outputs, I [trained the decoder to do it in six](training/README.md) on a single RTX 3090. To save memory, I quantized the transformer weights to 8 bits and changed the vocoder to decode the audio in chunks.

## Listen

**Caramel-2 plays first, then Honey TTS.** I used the same text, voice, tone and seed for each pair.

**Single takes:** [Wrong file](comparisons/debug.wav) · [Memory](comparisons/memory.wav) · [Orbit](comparisons/orbit.wav) · [The lighthouse](comparisons/lighthouse.wav) · [Eclipse](comparisons/moon.wav) · [Last train](comparisons/train.wav) · [The old piano](comparisons/piano.wav) · [Coffee](comparisons/coffee.wav)

Some of the single takes sound worse in v1. I ran three of the harder examples again, this time letting each model pick the best of four takes automatically.

**Best of four:** [Last train](comparisons/best-of-4/train.wav) · [The old piano](comparisons/best-of-4/piano.wav) · [Coffee](comparisons/best-of-4/coffee.wav)

## Run on a Mac

You’ll need Apple Silicon, [uv](https://docs.astral.sh/uv/) and [ffmpeg](https://ffmpeg.org/). Once you’ve downloaded the [weights](https://huggingface.co/markshugging/honey-tts), everything runs offline.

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

Open `generations/debug.wav`. Omit `--best-of 1` to let the model pick from four takes. For the web interface, run `.venv/bin/python web.py` and go to [localhost:7860](http://127.0.0.1:7860) to try both voices and all six tones.

## Credits and license

[Caramel-2](https://huggingface.co/naklecha/caramel-2) by Cloudy Softwares Inc. builds on [VoxCPM2](https://github.com/OpenBMB/VoxCPM) by OpenBMB. I worked with Claude Opus 5.5 and GPT-6.3 Astra on the code and evaluation.

I selected and tokenized English prompts from Amphion’s [Emilia-YODAS](https://huggingface.co/datasets/amphion/Emilia-Dataset) via a [CSV mirror](https://huggingface.co/datasets/Vyvo-Research/emilia-yodas-en-csv). Amphion lists this subset as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The mirror doesn’t specify a license.

[Apache 2.0](LICENSE). Keep the [NOTICE](NOTICE) and credit Cloudy when redistributing.
