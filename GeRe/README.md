
# GeRe Notes for sdft_tai_cl

This directory contains the GeRe-based continual-learning code used by this
repo. For the original GeRe project, method details, citation, and full upstream
documentation, read:

- https://github.com/Qznan/GeRe
- https://arxiv.org/abs/2508.04676

## Evaluation entrypoints

- `run_5task.sh`
  5-task continual-learning launcher for `sft` and `gere`.
- `run_5task_awq.sh`
  5-task AWQ launcher for `sft` and `gere`.
- `run_5task_awq_trust.sh`
  5-task AWQ launcher for `sft`, `gere`, and `gere_trust`.
- `run_5task_gere_lora.py`
  Python implementation used by the 5-task launchers.
- `run_15task_gere_lora.py`
  Python implementation for the 15-task evaluation.

The 5-task script currently defines order `7`:

```text
yelp, amazon, mnli, cb, copa
```

The 15-task script defines full 15-task orders for `4`, `5`, and `6`. Its order
`7` is a short debug order, not a 15-task evaluation.

## Replay data

Normal GeRe mode uses:

```text
gere/slimpajama/slimpajama_6B_chunk0_head1k.jsonl
```

Trust-retention GeRe mode uses:

```text
gere/trustworthy/trust_retention_mixed_80_20_1k.jsonl
```

`GeReTrainer` defaults to the SlimPajama replay file. `GeReTrustTrainer` defaults
to the trust-retention replay file.

## Container image

The Singularity/Apptainer image is not stored in this git repo. Put the image in:

```bash
/manolo_shared/hsin_img/
```

Then pass it to the launcher with `CONTAINER_IMAGE`.

Examples:

```bash
CONTAINER_IMAGE=/manolo_shared/hsin_img/gere_lora.img sbatch run_5task.sh gere
CONTAINER_IMAGE=/manolo_shared/hsin_img/gere_lora_awq.img sbatch run_5task_awq.sh gere
CONTAINER_IMAGE=/manolo_shared/hsin_img/gere_lora_awq.img sbatch run_5task_awq_trust.sh gere_trust
```

## External dependencies

The launchers expect a Slurm environment with Singularity available. The Python
scripts load models and datasets through Hugging Face, so the runtime must have
access to the needed model weights, datasets, local caches, and gated-model
credentials.

Default models include Llama 3.x and AWQ variants. Override `MODEL` and
`TOKENIZER_MODEL` if using a different local or Hugging Face model source.

## Outputs

By default the runs create:

- `ckpts/...`
  LoRA adapters, tokenizer files, and accuracy matrices.
- `gen_logs/...`
  Optional JSONL generation logs.
- `hidden/...`
  GeRe hidden-state cache and statistics.

These are runtime artifacts and are not required to be committed.
