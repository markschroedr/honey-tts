# Honey TTS 1.1

On my M4 MacBook Air, Honey TTS generated [16 prompts](benchmark-v1.1.json) **6.8× faster** than [Caramel-2](https://cloudy.so/caramel) (39.0 vs. 265.3 seconds) with **63% less peak MLX memory** (1.76 vs. 4.82 GB).

I used the defaults for both. Caramel-2 generates four takes and picks one. Honey now generates **one take**. I timed file generation after warmup on the 16 GB Air with a fan blowing on it. Honey produced 67.6 seconds of speech and Caramel-2 produced 71.0, so the difference per second of audio was 6.5×.

Honey is my experimental fork of the English text-to-speech model by [@naklecha](https://github.com/naklecha) and [Cloudy](https://cloudy.so). I [distilled the flow decoder](training/README.md) from 15 steps to six on one RTX 3090, quantized the transformer weights to 8 bits and changed the vocoder to decode in chunks. In [v1.0, with one take each](benchmark.json), that gave me 2.6× the audio throughput.

A lot of the bad takes went wrong in the first second. So in v1.1 I give the model a recording of its own voice saying “You know what?” and have it continue with your text. You only hear the continuation. The two openings come with the code, so **if you have v1.0, just update the code**. The weights haven’t changed.

## Listen

**Caramel-2 first, then Honey.** Same prompt, voice, tone and starting seed. These are all 16 pairs from the benchmark, including the ones I’d regenerate. I still hear some loss in quality, and a single take can go wrong.

[Blue scarf](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/01-blue-scarf.flac) · [Postcard](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/02-postcard.flac) · [Balcony](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/03-balcony.flac) · [Platform](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/04-platform.flac)

[Radio](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/05-radio.flac) · [Bridge](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/06-bridge.flac) · [Spare key](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/07-spare-key.flac) · [Window](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/08-window.flac)

[Corner](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/09-corner.flac) · [Cake](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/10-cake.flac) · [Battery](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/11-battery.flac) · [Wrong bag](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/12-wrong-bag.flac)

[Name](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/13-name.flac) · [Guitar](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/14-guitar.flac) · [Dinner bell](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/15-dinner-bell.flac) · [Side door](https://huggingface.co/markshugging/honey-tts/resolve/v1.1.0/v1.1/16-side-door.flac)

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
.venv/bin/python caramel.py --voice caramel-2-male --tone thinking --seed 3907 -o postcard.opus \
  "I kept the postcard. I don't really know why. I suppose I liked seeing my name in her handwriting."
```

Open `generations/postcard.opus`. Use `--best-of 4` for automatic selection or `-o postcard.wav` for WAV output. For the web interface, run `.venv/bin/python web.py` and go to [localhost:7860](http://127.0.0.1:7860) to try both voices and all six tones.

## Credits and license

[Caramel-2](https://huggingface.co/naklecha/caramel-2) by Cloudy Softwares Inc. builds on [VoxCPM2](https://github.com/OpenBMB/VoxCPM) by OpenBMB. I worked with Claude Opus 5.5 and GPT-6.3 Astra on the code and evaluation.

I selected and tokenized English prompts from Amphion’s [Emilia-YODAS](https://huggingface.co/datasets/amphion/Emilia-Dataset) via a [CSV mirror](https://huggingface.co/datasets/Vyvo-Research/emilia-yodas-en-csv). Amphion lists this subset as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The mirror doesn’t specify a license.

[Apache 2.0](LICENSE). Keep the [NOTICE](NOTICE) and credit Cloudy when redistributing.
