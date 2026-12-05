#!/bin/zsh
# v2: SAC, sparse reward, avoid_penalty -1, force_range 2, 300k steps; tactile 0/1 x 3 seeds.
cd "$(dirname $0)/.."
export PATH=$HOME/.local/bin:$PATH
mkdir -p runs_v2/logs
for seed in 0 1 2; do for t in 0 1; do
  out=runs_v2/sac_t${t}_sparse_s${seed}
  [[ -f $out/final_eval.csv ]] && continue
  while (( $(jobs -r | wc -l) >= 3 )); do sleep 5; done
  ( uv run python scripts/train.py --algo sac --tactile $t --reward sparse --seed $seed --steps 300000 --n_envs 4 \
      --force_range 2 --avoid_penalty -1 --out $out > runs_v2/logs/$(basename $out).log 2>&1; tail -1 runs_v2/logs/$(basename $out).log ) &
done; done
wait
echo MATRIX_V2_DONE
