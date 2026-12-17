#!/usr/bin/env bash
# Every run behind results/ssl/, in order. One 6 GB laptop GPU is enough.
# Runs whose result JSON already exists are skipped, so the script can be resumed.
#
#   bash scripts/ssl_reproduce.sh            # everything
#   STAGE=finetune bash scripts/ssl_reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
RUNS=${RUNS:-$HOME/data/av/ssl_runs}
STAGE=${STAGE:-all}
STEPS_FT=1200
PRE=results/ssl/pretrain
FT=results/ssl/finetune

pretrain() {  # name, extra args...
  local name=$1; shift
  [ -f "$PRE/$name.json" ] || $PY scripts/ssl_pretrain.py --name "$name" --save-dir "$RUNS" "$@"
}

finetune() {  # init, tag, fraction, seed, extra args...
  local init=$1 tag=$2 frac=$3 seed=$4; shift 4
  local fz=""
  [[ " $* " == *" --freeze "* ]] && fz="_frozen"
  local out="$FT/${tag}${fz}_f${frac}_s${seed}.json"
  [ -f "$out" ] && return 0
  local ck=()
  [ "$init" = ssl ] && ck=(--ckpt "$RUNS/$tag/backbone.pth" --tag "$tag")
  $PY scripts/ssl_finetune_det.py --init "$init" "${ck[@]}" --fraction "$frac" --seed "$seed" --steps $STEPS_FT "$@"
}

if [ "$STAGE" = all ] || [ "$STAGE" = data ]; then
  $PY scripts/ssl_fetch_unlabeled.py
  $PY scripts/ssl_prepare.py
fi

if [ "$STAGE" = all ] || [ "$STAGE" = pretrain ]; then
  # main method: SimCLR, full pretraining pool, 3000 steps x 256 frames
  pretrain simclr_full --method simclr --steps 3000 --batch 256
  # data scaling: whole drives, same number of steps
  pretrain simclr_d25 --method simclr --steps 3000 --batch 256 --data-fraction 0.25
  pretrain simclr_d50 --method simclr --steps 3000 --batch 256 --data-fraction 0.5
  # schedule length
  pretrain simclr_1k --method simclr --steps 1000 --batch 256
  # augmentation ablation: no colour jitter / grayscale
  pretrain simclr_nocolor --method simclr --steps 3000 --batch 256 --no-color
  # method comparison: DINO, multi-crop, EMA teacher
  pretrain dino_full --method dino --steps 3000 --batch 128
fi

if [ "$STAGE" = all ] || [ "$STAGE" = finetune ]; then
  for seed in 0 1 2; do
    for frac in 0.01 0.1 1; do
      finetune random random $frac $seed
      finetune imagenet imagenet $frac $seed
      finetune ssl simclr_full $frac $seed
    done
  done
  for tag in simclr_d25 simclr_d50 simclr_1k simclr_nocolor dino_full; do
    for seed in 0 1 2; do finetune ssl $tag 0.1 $seed; done
  done
  # frozen trunk: only FPN + heads train
  finetune random random 1 0 --freeze
  finetune imagenet imagenet 1 0 --freeze
  finetune ssl simclr_full 1 0 --freeze
  finetune ssl dino_full 1 0 --freeze
fi

$PY scripts/ssl_report.py --main simclr_full
