#!/bin/bash
# Head-only upper bound on the full candidate pool + contextual k-center at 1% (seed 0).
cd /root/EfficientMultiPathformerFinetuning
source /venv/main/bin/activate >/dev/null
SC=city_15_indianapolis_3p5
CK=weights/first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth
COMMON="--scenario $SC --pretrained-checkpoint $CK --data-dir deepmimo_scenarios --selection-seed 0 --epochs 100 --batch-size 128 --finetune-scope heads"
R1=${SC}_full_all_heads_seed0
R2=${SC}_contextual_k_center_p0p01_heads_seed0
rm -f outputs/runs/$R1.csv outputs/runs/$R2.csv
PYTHONUNBUFFERED=1 python -u finetune.py $COMMON --selection-strategy full \
  --csv-log-file outputs/runs/$R1.csv --experiment-name $R1 > outputs/logs/$R1.log 2>&1 &
PYTHONUNBUFFERED=1 python -u finetune.py $COMMON --selection-strategy contextual_k_center --budget-fraction 0.01 \
  --csv-log-file outputs/runs/$R2.csv --experiment-name $R2 > outputs/logs/$R2.log 2>&1 &
wait
echo ALL_DONE
