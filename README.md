# sdft_tai_cl

This repository contains continual-learning evaluation code built around the
GeRe trainer and task-order scripts.

For the upstream GeRe method, paper, and original project documentation, see:

- https://github.com/Qznan/GeRe
- https://arxiv.org/abs/2508.04676

## What matters here

- `GeRe/run_5task.sh`
  Runs the 5-task continual-learning evaluation with SFT or GeRe.
- `GeRe/run_5task_awq.sh`
  Runs the 5-task AWQ evaluation with SFT or GeRe.
- `GeRe/run_5task_awq_trust.sh`
  Runs the 5-task AWQ evaluation with SFT, GeRe, or trust-retention GeRe.
- `GeRe/run_5task_gere_lora.py`
  Python entrypoint used by the 5-task launchers.
- `GeRe/run_15task_gere_lora.py`
  Python entrypoint for the 15-task evaluation.
- `GeRe/gere/slimpajama/slimpajama_6B_chunk0_head1k.jsonl`
  Default replay corpus used by normal GeRe mode.
- `GeRe/gere/trustworthy/trust_retention_mixed_80_20_1k.jsonl`
  Replay corpus used by `gere_trust` mode.

## Container image

The Singularity/Apptainer image is not stored in this git repo. It should be
placed under:

```bash
/manolo_shared/hsin_img/
```

Use `CONTAINER_IMAGE` to point the launchers at the image:

```bash
CONTAINER_IMAGE=/manolo_shared/hsin_img/gere_lora.img sbatch GeRe/run_5task.sh gere
```

For AWQ runs:

```bash
CONTAINER_IMAGE=/manolo_shared/hsin_img/gere_lora_awq.img sbatch GeRe/run_5task_awq.sh gere
CONTAINER_IMAGE=/manolo_shared/hsin_img/gere_lora_awq.img sbatch GeRe/run_5task_awq_trust.sh gere_trust
```

## External requirements

The evaluation scripts load models and datasets through Hugging Face APIs. Make
sure the runtime environment has access to the required model weights, dataset
cache or network access, and any gated-model credentials needed for Llama
models.

See `GeRe/README.md` for the GeRe-specific notes in this repo.
