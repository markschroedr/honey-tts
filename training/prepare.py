"""Prepare English lines on the Mac using the same tokenizer and tone prefixes as inference."""

from pathlib import Path
import json, random, sys
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from caramel import STYLES, VOICES, CaramelTokenizer, AUDIO_START_ID

tok = CaramelTokenizer(Path("teacher/tokenizer.json"))


def encode(text, tone):
    return tok.encode((f"({STYLES[tone]})" if STYLES[tone] else "") + text) + [
        AUDIO_START_ID
    ]


rng = random.Random(608)
rows = []
for i, line in enumerate(Path("lines.jsonl").read_text().splitlines()):
    tone = rng.choices(list(STYLES), weights=(6, 1, 1, 1, 1, 0.5))[0]
    text = json.loads(line)["text"]
    ids = encode(text, tone)
    rows.append(dict(line=i, ids=ids, tone=tone, voice=VOICES[i % 2]))
Path("tokens.json").write_text(json.dumps(rows, separators=(",", ":")))
print(
    len(rows),
    "rows; token lengths",
    np.percentile([len(r["ids"]) for r in rows], [0, 50, 95, 100]),
)
