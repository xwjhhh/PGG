"""Run only the reported comparisons, inside a NEW work tree made by prepare.py."""
import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

W = Path(__file__).resolve().parent
R = W / "runs"
ORDERS = (38, 48, 53, 63, 101)
STOCK = R / "cl33/stock/src"
MAIN = {
    "always": ("cl76/score76.py", "all", "rolling_all", 0),
    "never": ("cl76/score76.py", "off", "rolling_off", 0),
    "hindsight": ("cl76/score76.py", "base", "rolling_base", 0),
    "return": ("cl87/score87.py", "all", "utility_all_return", 8),
    "stay": ("cl87/score87.py", "all", "utility_all_stay", 32),
}


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def run(args, log, src=STOCK, **flags):
    cmd = [sys.executable, "-B", "-u", *map(str, args)]
    print(f"{log.relative_to(W)}   {shlex.join(cmd)}", flush=True)
    assert (src / "blinkmimic/networks.py").is_file()
    if args[0] != "-m":
        assert (R / args[0]).is_file(), args[0]
    if opts.plan:
        return
    env = os.environ.copy()
    for key in ("PYTHONOPTIMIZE", "BM_EVAL_FD"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(src), OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=opts.gpu,
               **{k: str(v) for k, v in flags.items()})
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as stream:
        subprocess.run(cmd, cwd=R, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def stage(n, t):
    return R / f"cl{n}" / ("common" if t == 1 else "jacobian") / f"T{t}"


def train():
    # T1–T7 are trained once per distinct prefix. Shared stages are copied
    # after they finish so that later source paths and checks still resolve.
    shared = load(W / "shared_stages.json")
    for n in ORDERS:
        for t in range(1, 8):
            d = stage(n, t)
            name = d.relative_to(W).as_posix()
            if name in shared:
                print("Reuse", name, "<-", shared[name])
                if not opts.plan:
                    shutil.copytree(W / shared[name], d)
                continue
            cfg = load(W / "config" / name / "args.json")
            prev = stage(n, t - 1) if t > 1 else None
            motion = R / f"cl{n}/tasks/T{t}"
            src = R / ("cl33/continual/src" if t == 1 else f"cl{n}/jacobian_src/src")
            assert cfg["seed"] == 0 and cfg["iterations"] == 500 * t
            cfg.update(log_dir=str(d), motion_dir=str(motion), resume=str(prev / "last.pt") if prev else None)
            argv = ["-m", "blinkmimic.train"]
            for key, value in cfg.items():
                if value is None or value is False:
                    continue
                argv.append("--" + key)
                if value is not True:
                    argv.append(str(value))
            flags = {}
            if prev:
                flags.update(MODE34="transfer", COEF34="0.5", CONTROL35="fixed", JAC_COEF="0.18",
                             JAC_EPS="0.03", MOMENTS35=prev / "mem/joint.npz", LOCAL36=prev / "mem/recover.npz")
            if not opts.plan and d.exists():
                raise FileExistsError(d)
            run(argv, d / "train.log", src, **flags)
            if not opts.plan:
                assert load(d / "args.json") == cfg, f"Training arguments changed at {d}"
                assert (d / "last.pt").is_file()
                with (d / "train_log.csv").open() as f:
                    assert int(list(csv.DictReader(f))[-1]["iteration"]) == t * 500
            # These passes generate the statistics consumed by the next stage
            # or the adaptive router. No extra final comparisons are run.
            if t < 7 or n in (48, 101):
                scorer = "cl101/score_stage.py" if n == 101 else f"cl{n}/score{n}.py"
                cmd = [scorer, "--run_dir", d, "--iteration", 500*t, "--reps", 4,
                       "--motion_dir", motion, "--output", d / "current.json", "--mem_out", d / "mem"]
                if prev:
                    cmd.extend(["--mem_in", prev / "mem"])
                run(cmd, d / "current.log")


def build():
    run(["cl76/build76.py", "rolling"], W / "logs/rolling.log", R / "cl38/jacobian_src/src")
    for order in ORDERS:
        run(["cl110/build110.py", order, "adaptive"], W / f"logs/order{order}.log", R / "cl38/jacobian_src/src")


def evaluate():
    # The caller chooses one evaluation device per invocation. The original
    # second record of return does not exist.
    for name, (program, rule, stem, patch) in MAIN.items():
        if opts.action not in ("all", "main", name) or (opts.repeat == 2 and name == "return"):
            continue
        out = W / "results" / program.split("/")[0] / f"g{opts.repeat-1}" / (stem + ".json")
        score(program, rule, R / "cl76/rolling", out, DECISION_PERIOD=32, PATCH_STEPS=patch or 32)
    if opts.action in ("all", "appendix", "dwell", "adaptive"):
        for order in ORDERS:
            if opts.order and order != opts.order:
                continue
            for folder, rule in (("cl110", "adaptive"), ("cl114", "dwell")):
                if opts.action not in ("all", "appendix", rule):
                    continue
                out = W / f"results/{folder}/order{order}" / (rule + ("_r2" if opts.repeat == 2 else "") + ".json")
                score(f"{folder}/score{folder[2:]}.py", rule, R / f"cl110/order{order}/adaptive", out)


def score(program, rule, weights, out, **flags):
    if mode == "eval" or not opts.plan:
        assert (weights / "last.pt").is_file(), weights
    if out.exists() and not opts.plan:
        raise FileExistsError(out)
    run([program, rule, "--run_dir", weights, "--iteration", 3500, "--reps", 4,
         "--motion_dir", W / "data/lafan1_g1", "--output", out], out.with_suffix(".log"), **flags)
    if not opts.plan:
        report = load(out)
        print(out, report["strict_pass"], "/", report["total"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", nargs="?", choices=["all", "main", "appendix", *MAIN, "dwell", "adaptive", "train", "build"], default="all")
    cli.add_argument("--plan", action="store_true", help="List commands without writing data or using the GPU.")
    cli.add_argument("--repeat", type=int, choices=(1, 2), default=1)
    cli.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    cli.add_argument("--order", type=int, choices=ORDERS)
    opts = cli.parse_args()
    if not (W / "mode.txt").is_file() or not __debug__:
        cli.error("Use prepare.py first, then run this script in the new directory with assertions enabled.")
    mode = (W / "mode.txt").read_text().strip()
    if opts.order and opts.action not in ("dwell", "adaptive", "appendix"):
        cli.error("--order is for appendix evaluations.")
    if opts.action == "return" and opts.repeat == 2:
        cli.error("The paper reports only one PGG-return record.")
    if opts.action == "train" and mode != "train":
        cli.error("Use a new workspace prepared in train mode.")
    if opts.action == "build" and mode not in ("build", "train"):
        cli.error("Use a workspace prepared for build or train.")
    if opts.action == "train":
        train()
    elif opts.action == "build":
        build()
    else:
        evaluate()
