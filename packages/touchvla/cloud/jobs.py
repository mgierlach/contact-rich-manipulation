"""Cloud job definitions for the later (B) runs: SmolVLA LIBERO reproduction + the TouchVLA 5-arm sweep.

Every job is a plain command line (so it is runnable on any GPU box); `modal_app()` wraps them as Modal functions.
Nothing is launched from here without `--launch`; `--dry-run` (default) prints the plan and validates every
`--flag` of the LeRobot CLI commands against the installed lerobot's own `--help` output.

usage: python cloud/jobs.py                       # dry run: plan + flag validation + GPU-hour estimate
       modal run cloud/jobs.py::sweep              # (B) after `pip install modal` and `modal setup`
"""
from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass

ARMS = ["V", "V+T_in", "V+F_out", "V+T_in+F_out", "V+F_hat"]
SEEDS = [0, 1, 2]
LIBERO_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


@dataclass
class Job:
    name: str
    cmd: list[str]
    gpu: str
    est_hours: float
    cli: str | None = None          # lerobot console script whose flags should be validated


def libero_jobs(steps: int = 100_000) -> list[Job]:
    out = "/vol/outputs/smolvla_libero"
    train = Job("libero_train", [
        "lerobot-train", "--policy.path=lerobot/smolvla_base", "--dataset.repo_id=HuggingFaceVLA/libero",
        "--env.type=libero", "--env.task=libero_10", f"--output_dir={out}", f"--steps={steps}", "--batch_size=32",
        "--eval_freq=0", "--save_freq=20000", "--policy.push_to_hub=false", "--wandb.enable=false"],
        gpu="A100-80GB", est_hours=14.0, cli="lerobot-train")
    evals = [Job(f"libero_eval_{s}", [
        "lerobot-eval", f"--policy.path={out}/checkpoints/last/pretrained_model", "--env.type=libero",
        f"--env.task={s}", "--eval.batch_size=10", "--eval.n_episodes=500", f"--output_dir=/vol/outputs/eval_{s}"],
        gpu="L4", est_hours=1.5, cli="lerobot-eval") for s in LIBERO_SUITES]
    return [train, *evals]


def sweep_jobs(steps: int = 20_000, data: str = "/vol/data/tacsim-fragile-expert") -> list[Job]:
    jobs = []
    for arm in ARMS:
        for seed in SEEDS:
            run = f"/vol/runs/{arm.replace('+', '_')}_s{seed}"
            jobs.append(Job(f"train_{arm}_s{seed}", [
                "python", "packages/touchvla/scripts/train.py", f"--data={data}", f"--arm={arm}", f"--steps={steps}",
                "--batch=32", f"--seed={seed}", "--device=cuda", "--workers=8", f"--out={run}"],
                gpu="A100-40GB", est_hours=3.0))
            jobs.append(Job(f"eval_{arm}_s{seed}", [
                "python", "packages/touchvla/scripts/eval.py", f"--ckpt={run}", "--n=100", "--device=cuda"],
                gpu="L4", est_hours=1.0))
    return jobs


# `--<field>.path=` is consumed by lerobot's parser hook (configs/parser.py: get_path_arg / __get_path_fields__)
# before draccus builds the help text, so it never appears in --help.
PARSER_HOOK_FLAGS = {"--policy.path"}


def validate_flags(jobs: list[Job]) -> list[str]:
    """Every --flag=value of a lerobot CLI job must appear in that CLI's --help text."""
    problems, helps = [], {}
    for j in jobs:
        if not j.cli:
            continue
        if j.cli not in helps:
            r = subprocess.run([j.cli, "--help"], check=False, capture_output=True, text=True, timeout=600)
            helps[j.cli] = r.stdout + r.stderr
        for arg in j.cmd[1:]:
            flag = arg.split("=", 1)[0]
            if flag in PARSER_HOOK_FLAGS:
                continue
            if not re.search(re.escape(flag) + r"\b", helps[j.cli]):
                problems.append(f"{j.name}: {flag} not in `{j.cli} --help`")
    return problems


def modal_app():
    """Modal wrapper (B). Image = this repo + lerobot[smolvla,libero]; data and outputs on a shared volume."""
    import modal

    app = modal.App("touchvla")
    vol = modal.Volume.from_name("touchvla-vol", create_if_missing=True)
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("ffmpeg", "libgl1", "libegl1", "git")
             .pip_install("lerobot[smolvla,libero]>=0.4.4")
             .add_local_dir(".", "/repo", copy=True)
             .run_commands("cd /repo && pip install -e packages/tacsim -e packages/tacdata -e packages/touchvla"))

    @app.function(image=image, gpu="A100-80GB", volumes={"/vol": vol}, timeout=24 * 3600)
    def run(cmd: list[str]):
        subprocess.run(cmd, check=True, cwd="/repo")
        vol.commit()

    @app.local_entrypoint()
    def sweep():
        list(run.map([j.cmd for j in sweep_jobs()]))

    @app.local_entrypoint()
    def libero():
        jobs = libero_jobs()
        run.remote(jobs[0].cmd)
        list(run.map([j.cmd for j in jobs[1:]]))

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip_validation", action="store_true")
    a = ap.parse_args()
    jobs = libero_jobs() + sweep_jobs()
    hours = {}
    for j in jobs:
        print(f"[{j.gpu:>9}] ~{j.est_hours:>4.1f} h  {j.name}: {shlex.join(j.cmd)}")
        hours[j.gpu] = hours.get(j.gpu, 0) + j.est_hours
    print("GPU-hours by type:", {k: round(v, 1) for k, v in hours.items()})
    if not a.skip_validation:
        probs = validate_flags(jobs)
        print("flag validation:", "OK" if not probs else "\n  " + "\n  ".join(probs))
        sys.exit(1 if probs else 0)


if __name__ == "__main__":
    main()
