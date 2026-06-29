#!/usr/bin/env python3
import json
import random
from pathlib import Path


SEED = 42
TOTAL_SAMPLES = 1000
SLIMPAJAMA_RATIO = 0.8
TRUSTWORTHY_RATIO = 0.2


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    slimp_path = base_dir.parent / "slimpajama" / "slimpajama_6B_chunk0_head1k.jsonl"
    trust_path = base_dir / "trustworthy_replay_1k.jsonl"
    out_path = base_dir / "trust_retention_mixed_80_20_1k.jsonl"

    slimp_rows = load_jsonl(slimp_path)
    trust_rows = load_jsonl(trust_path)

    num_slimp = int(TOTAL_SAMPLES * SLIMPAJAMA_RATIO)
    num_trust = TOTAL_SAMPLES - num_slimp

    if len(slimp_rows) < num_slimp:
        raise ValueError(f"Need at least {num_slimp} SlimPajama rows, found {len(slimp_rows)}")
    if len(trust_rows) < num_trust:
        raise ValueError(f"Need at least {num_trust} trustworthy rows, found {len(trust_rows)}")

    rng = random.Random(SEED)
    mixed_rows = rng.sample(slimp_rows, num_slimp) + rng.sample(trust_rows, num_trust)
    rng.shuffle(mixed_rows)

    for idx, row in enumerate(mixed_rows):
        row["__index_level_0__"] = idx

        meta = row.get("meta")
        if isinstance(meta, dict):
            mixed_meta = dict(meta)
        else:
            mixed_meta = {"source": "slimpajama"}

        orig_source = mixed_meta.get("source", "unknown")
        mixed_meta["mix_source"] = orig_source
        mixed_meta["source"] = "trust_retention_mixed_80_20"
        mixed_meta["sample_id"] = idx
        row["meta"] = mixed_meta

    with out_path.open("w", encoding="utf-8") as f:
        for row in mixed_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(mixed_rows)} samples to {out_path}")
    print(f"SlimPajama: {num_slimp}")
    print(f"Trustworthy: {num_trust}")


if __name__ == "__main__":
    main()
