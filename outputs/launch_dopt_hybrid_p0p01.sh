#!/bin/bash
# 1% head-only runs for contextual D-optimal and FL/D-optimal hybrids (seed 0).
cd /root/EfficientMultiPathformerFinetuning
source /venv/main/bin/activate >/dev/null
SC=city_15_indianapolis_3p5
launch() {  # strategy variant_tag extra_args...
  local strategy=$1 tag=$2; shift 2
  local run=${SC}_${strategy}${tag}_p0p01_heads_seed0
  rm -f outputs/runs/${run}.csv
  PYTHONUNBUFFERED=1 python -u finetune.py --scenario $SC \
    --pretrained-checkpoint weights/first_step_residual_corridor_concat_27scenarios_44710a4a_best_model_checkpoint.pth \
    --data-dir deepmimo_scenarios --selection-strategy $strategy --selection-seed 0 \
    --budget-fraction 0.01 --epochs 100 --batch-size 128 --finetune-scope heads \
    --csv-log-file outputs/runs/${run}.csv --experiment-name $run "$@" \
    > outputs/logs/${run}.log 2>&1 &
  echo "$run PID $!"
}
launch contextual_d_optimal _lam1 --dopt-lambda 1
launch contextual_d_optimal _lam0.1 --dopt-lambda 0.1
launch contextual_hybrid _a0.5_lam1 --hybrid-alpha 0.5 --dopt-lambda 1
launch contextual_hybrid _a0.75_lam1 --hybrid-alpha 0.75 --dopt-lambda 1
wait
echo ALL_DONE
