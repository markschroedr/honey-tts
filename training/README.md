# Training the six-jump decoder

These scripts implement the Honey TTS v1 recipe. They need your own English prompts and the original [Caramel-2](https://huggingface.co/naklecha/caramel-2) weights. They are not needed for inference. The exact prompt list and intermediate states are not distributed, so expect a new checkpoint, not a byte-for-byte reconstruction.

## 1. Prepare on Apple Silicon

Set up the Python environment in the [main README](../README.md). From the repository root:

```bash
mkdir training-data && cd training-data
../.venv/bin/hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors voices.safetensors vocoder.safetensors --local-dir teacher
# Supply lines.jsonl: one JSON object with a text field per line.
../.venv/bin/python ../training/prepare.py
```

Use several thousand distinct short English lines you have permission to use. The tokenizer assigns voices alternately and samples six tones. The collector uses a 384-position cache including voice, prompt and generated speech. Long prompts may not fit. Use a fresh data directory if you change the prompts or teacher.

## 2. Collect and train on Linux with CUDA

Copy `tokens.json` and `teacher/` to `training-data/` beside `training/` on the CUDA machine. Run from `training-data/`. Use Python 3.12 with NumPy, safetensors and a CUDA build of PyTorch supporting BF16 and grouped-query attention. Tested with PyTorch 2.11.0+cu128 on an RTX 3090.

```bash
python ../training/teacher.py --batches 106
python ../training/train.py run --steps 11000 --pause-at 500
python ../training/train.py run --steps 11000 --resume
```

- The first command saves up to 106 new batches of 48 lines in `trajectories/`. It skips existing shards. The teacher never renders WAV files.
- The trainer keeps the dataset in host RAM. It reserves every 23rd line for validation and samples up to 1,024 held-out patches. Ensure both splits contain usable lines.
- The optional pause matches the v1 run. To train continuously, omit `--pause-at 500` and skip the resume command. Only resume a checkpoint you created.
- The trainer writes `run/step11000.safetensors` and logs substep loss, rollout loss and held-out relative error. Lower latent error does not guarantee better speech.

## 3. Export on Apple Silicon

Bring `step11000.safetensors` back to the Mac’s `training-data/` directory. From that directory:

```bash
../.venv/bin/python ../training/export.py step11000.safetensors ../weights-student
../.venv/bin/python ../caramel.py --weights ../weights-student --best-of 1 'The next train leaves in five minutes.'
```

## What v1 learned

- Teacher: Caramel-2. Keep the planner, voice conditioning and vocoder frozen. Train the flow estimator only.
- Per 160 ms patch: save the planner state, previous acoustic patch, initial noise and teacher states after updates 2, 5, 8, 10, 12 and 15.
- Student: retain classifier-free guidance. Feed each jump length to the delta-time embedding. Minimize mean per-jump MSE plus the final MSE from the student's full rollout.
- AdamW, batch 28, peak learning rate 3e-6, 200-update warm-up, cosine decay, gradient norm limit 1.0.
- Honey TTS used 4,799 training lines (242,103 patches) and 234 held-out lines from the English Emilia-YODAS text pool. See [attribution](../README.md#credits-and-license). No DailyDialog pilot checkpoints were used.
