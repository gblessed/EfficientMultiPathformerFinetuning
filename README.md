# Standalone MultiPathFormer fine-tuning

This directory is independent of `/root/PathFormer`: none of its Python files
imports code or assets from that research workspace. It contains the single-
scenario corridor/residual fine-tuning workflow, the released foundation
checkpoint, one DeepMIMO scenario, and the relative-scaling plot.

## Environment

The instance environment is already prepared at `/venv/main`. For a fresh
environment, install the packages in `requirements.txt` using a CUDA-compatible
PyTorch wheel.

## One-batch smoke test

Run from any directory:

```bash
source /venv/main/bin/activate
cd /root/multipathformer_finetuning
python finetune.py \
  --scenario city_2_chicago_3p5 \
  --epochs 1 \
  --batch-size 1 \
  --max-train-batches 1 \
  --max-eval-batches 1 \
  --experiment-name smoke
```

The default checkpoint, scenario folder, CSV, and output checkpoint paths are
resolved relative to this directory. Override them with
`--pretrained-checkpoint`, `--data-dir`, `--csv-log-file`, and
`--checkpoint-dir`.

## Label-free subset strategies

The fine-tuner can restrict the fixed 80% candidate pool while leaving the 20%
evaluation split unchanged. The available strategies are `clustered`, `random`,
`spatial_coverage`, and `environmental_coverage`. For example:

```bash
python finetune.py \
  --scenario city_15_indianapolis_3p5 \
  --selection-strategy spatial_coverage \
  --budget-fraction 0.05 \
  --selection-seed 0
```

Each selected subset is recorded under `outputs/selection_manifests/`. The
manifest contains candidate-local indices, split and selection seeds, budget,
and feature configuration. Environmental coverage standardizes the label-free
RAG vectors and retains 95% PCA variance by default; pass
`--environment-pca-variance 1.0` to disable PCA. The First-Path Codebook and
prompt normalization are fitted only after applying the selected subset.

## Plot

```bash
cd /root/multipathformer_finetuning
python plot_relative_scaling.py
```

This writes `sionna_rt_relative_scaling.pdf` and
`sionna_rt_relative_scaling.png` next to the script when run as shown.
# EfficientMultiPathformerFinetuning
