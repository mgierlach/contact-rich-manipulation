#!/bin/zsh
# DAgger on the grip channel: 3 iterations per variant, each = collect 120 policy rollouts (training seeds 60000+,
# disjoint from the 50000+ evaluation seeds) -> fine-tune 5k steps on expert + all DAgger data -> evaluate 100
# held-out episodes with temporal ensembling (same protocol as the BC table). Plus a control: the same 5k-step
# fine-tune on expert data only, to separate DAgger from extra training. Every step is skipped if already done.
# usage: zsh scripts/run_dagger.sh            (from packages/touchpolicy)
set -e
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
R=../../runs; D=../../data; EXPERT=$D/tacsim-fragile-expert; N=120; STEPS=5000
PY=(uv run --no-sync python)

evaluate() {  # $1 = checkpoint dir
  [[ -f $1/eval_fragile_ens100.csv ]] || $PY scripts/eval_act.py --ckpt $1 --n 100 --split fragile --seed0 50000 \
      --ensemble 0.01 --tag _ens100 > $1/eval.log 2>&1
  echo "$(date +%H:%M) eval $1: $(grep -m1 -A1 'variant' $1/eval.log | tail -1)"
}

run_variant() {  # $1 = vision_touch | vision, $2 = short name
  local base=$R/act_$1_s0 prev=$R/act_$1_s0 dag=()
  for it in 1 2 3; do
    local data=$D/dagger_$2/iter$it out=$R/dagger_$2_it$it
    [[ -f $data/DONE ]] || { echo "$(date +%H:%M) collect $data from $prev"
      $PY scripts/dagger.py collect --ckpt $prev --out $data --n $N --seed0 $((60000 + 1000 * it)) > $R/logs/dagger_$2_collect$it.log 2>&1; }
    dag+=($data)
    [[ -f $out/train_log.json ]] || { echo "$(date +%H:%M) train $out on expert + ${#dag} DAgger sets"
      $PY scripts/dagger.py train --base $base --init $prev --expert $EXPERT --dagger $dag --steps $STEPS \
          --out $out > $R/logs/dagger_$2_train$it.log 2>&1; }
    evaluate $out
    prev=$out
  done
}

mkdir -p $R/logs
run_variant vision_touch vt
# control: same fine-tune budget on expert data only (the DAgger share set to 0 by passing the expert set as "DAgger")
C=$R/dagger_vt_control
[[ -f $C/train_log.json ]] || $PY scripts/dagger.py train --base $R/act_vision_touch_s0 --init $R/act_vision_touch_s0 \
    --expert $EXPERT --dagger $EXPERT --dagger_share 0 --steps $STEPS --out $C > $R/logs/dagger_vt_control.log 2>&1
evaluate $C
run_variant vision v
echo DAGGER_DONE
