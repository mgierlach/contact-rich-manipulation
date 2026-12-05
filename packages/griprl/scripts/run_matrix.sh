#!/bin/zsh
# Full P4-A matrix: {ppo,sac} x {tactile 0,1} x {sparse,dense} x seeds {0,1,2}; 3 runs in parallel.
cd "$(dirname $0)/.."
export PATH=$HOME/.local/bin:$PATH
jobs_list=()
for seed in 0 1 2; do for algo in ppo sac; do for t in 0 1; do for r in sparse dense; do
  steps=300000; [[ $algo == sac ]] && steps=150000
  jobs_list+=("$algo $t $r $seed $steps")
done; done; done; done
run() {
  local algo=$1 t=$2 r=$3 seed=$4 steps=$5 out=runs/${1}_t${2}_${3}_s${4}
  [[ -f $out/final_eval.csv ]] && { echo "skip $out"; return; }
  uv run python scripts/train.py --algo $algo --tactile $t --reward $r --seed $seed --steps $steps --n_envs 4 \
     --out $out > runs/logs/$(basename $out).log 2>&1
  tail -1 runs/logs/$(basename $out).log
}
mkdir -p runs/logs
for j in "${jobs_list[@]}"; do
  while (( $(jobs -r | wc -l) >= 3 )); do sleep 5; done
  run ${=j} &
done
wait
echo MATRIX_DONE
