# touchpolicy: ACT with and without touch, DAgger on the grip, and label-free demo curation

> **In plain words.** Teaches a robot by imitation (copying expert demonstrations), with and without touch, and finds out why copying alone still crushes things: the robot never sees what happens when it squeezes too hard. DAgger fixes much of that by letting the robot act and having the expert correct its grip. Also here: spotting bad demonstrations without being told which ones failed.

## ACT ablation
Same data (527 successful privileged-expert demos), same architecture, only the inputs differ: `vision` (front and
wrist cameras + joint state) vs `vision_touch` (plus 72 taxels and 2 pad forces through ACT's environment-state
token). Closed-loop evaluation on 100 held-out instances.

| policy | execution | success [95% CI] | crushed | not grasped |
|---|---|---|---|---|
| ACT vision | 8-step chunks | 2% [1, 7] | 46% | 40% |
| ACT vision + touch | 8-step chunks | 10% [6, 17] | 57% | 25% |
| ACT vision | temporal ensembling | 13% [8, 21] | 64% | 4% |
| ACT vision + touch | temporal ensembling | 20% [13, 29] | 64% | 4% |

- **Touch helps the policy grasp but doesn't make it gentle.** With ensembling both policies grasp, then both crush
  64% of items at the same median peak grip (3.76 vs 3.69 N; the scripted controllers use about 2.9 N).
- **Why:** the expert's gripper command is the output of a force-feedback loop that eases off as pad force rises.
  Behaviour cloning copies the average command, not the loop. The policy never sees what happens after squeezing too
  hard, so it has nothing to learn the correction from. RL with touch, which does experience its own crushes, reaches
  80% (`griprl`).
- Two bugs found on the way, each with a before/after in [DECISIONS.md](DECISIONS.md): the gripper channel needed
  log-space normalisation (sub-newton differences vanished in the default normalisation), and chunked open-loop
  execution compounded drift (temporal ensembling fixed it).
- The fix, DAgger on the grip channel, is below.

## DAgger on the grip channel (`scripts/dagger.py`)
The policy drives; in every state it reaches, the privileged expert's force loop labels the grip torque it should
have commanded (the expert is a phase planner and can't take over the arm, so arm channels of these frames are left
out of the loss). 3 rounds × 120 rollouts on seeds disjoint from evaluation, each followed by a 5k-step fine-tune on
expert + all DAgger data. Same 100 held-out instances and temporal ensembling as the table above.

![dagger](results/dagger/dagger.png)

| policy | BC | round 1 | round 2 | **round 3** [95% CI] | crushed, BC → round 3 | not grasped, BC → round 3 |
|---|---|---|---|---|---|---|
| ACT vision + touch | 20% | 28% | 18% | **36%** [27, 46] | 64% → 47% | 4% → 10% |
| ACT vision | 13% | 28% | 22% | **30%** [22, 40] | 64% → 48% | 4% → 12% |
| control: same fine-tune, expert data only (vision + touch) | 20% | 22% | | | 64% → 63% | |

- **Showing the policy the corrected grip fixes what imitation missed.** On the same 100 instances, round 3 succeeds
  where BC failed in 24 episodes and the reverse in 8 (vision + touch, exact McNemar p = 0.007); vision only: 19 vs 2
  (p < 0.001). The control, the same fine-tune without DAgger data, changes nothing (8 vs 6, p = 0.79), so the gain
  comes from the labels, not from extra training.
- **Touch adds no measurable gain on top.** Round 3 with touch vs without: 36% vs 30%, 16 vs 10 paired episodes
  (p = 0.33). The corrector already supplies the force feedback, and the camera shows when the jaw is closing; touch
  may matter only once crushes are rare and the remaining margin is small. One training seed, so this is "no
  evidence of a difference", not "no difference".
- **Not monotonic, and not solved.** Both variants dip at round 2 before improving. Crushes are still 47% against the
  privileged expert's 6%, and the policies now under-grip more often (not grasped 4% → 10–12%).

```bash
zsh scripts/run_dagger.sh                                   # ~4 h on an M-series laptop; resumable, finished steps are skipped
uv run python scripts/analyse_dagger.py                     # results/dagger: summary.csv, paired.csv, dagger.png
uv run python scripts/analyse_dagger.py --from-results      # rebuild from the committed per-episode evals
```

## Label-free curation (`scripts/curate_subsets.py`)
450 teleoperated demos from three operators of different quality (`tacsim-fragile-noisy`). Five rules use only what
a real logger records, commanded actions and pad forces, with no outcome labels: jitter, never grasped, grip lost,
over-force for the category, and terminated early. They flag 182 of 450 episodes: **94.1% of the failed demos, at
87.4% precision**. Kept data goes from 62% to 96% successful demos. The policy-training comparison was not run:
ACT's 20% ceiling is below the level where a curation effect could be measured (see the report's section 5).

```bash
uv run python scripts/train_act.py --data ../../data/tacsim-fragile-expert --variant vision_touch --steps 20000 \
    --out ../../runs/act_vision_touch_s0 --seed 0
uv run python scripts/eval_act.py --ckpt ../../runs/act_vision_touch_s0 --n 100 --split fragile --seed0 50000 --ensemble 0.01
uv run python scripts/curate_subsets.py --data ../../data/tacsim-fragile-noisy --out ../../runs/a7
```
