"""Export a trained decoder and original Caramel-2 weights as a Honey TTS Q8 bundle on Apple Silicon."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caramel import CaramelAcousticModel, quant_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = Path("teacher")
    mx.set_cache_limit(128 * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    cfg = json.loads((source / "config.json").read_text())
    model = CaramelAcousticModel(cfg)
    model.load_checkpoint(source / "model.safetensors", args.student)
    quant = dict.fromkeys(
        ("embed", "base_lm", "residual_lm", "feat_encoder", "estimator"), 8
    )
    nn.quantize(model, class_predicate=lambda p, m: quant_spec(p, m, quant))
    args.output.mkdir(parents=True, exist_ok=False)
    notice = (
        "Modified from Cloudy's Caramel-2 by Mark Schroeder: "
        "six-step guided decoder distillation and 8-bit transformer quantization."
    )
    mx.save_safetensors(
        str(args.output / "model.safetensors"),
        dict(tree_flatten(model.parameters())),
        metadata={"modification_notice": notice},
    )
    cfg.update(
        quantization=quant,
        distilled_steps=6,
        distilled_cfg=True,
        modification_notice=notice,
    )
    (args.output / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in ("tokenizer.json", "voices.safetensors", "vocoder.safetensors"):
        shutil.copyfile(source / name, args.output / name)


if __name__ == "__main__":
    main()
