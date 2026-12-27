"""论文主表与联合训练对照。每次只准备一个顺序、一个训练种子。
核对更新数和训练环境步数。后续用同一评测器比较全身严格通过率和完成度。
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ORDERS = (38, 48, 53, 63, 101)
STEPS_PER_STAGE = (500 * 5 // 2 + 64) * 4096
MEMORY = ("moments", "joint", "recover")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(n, t):
    return f"runs/cl{n}/" + ("common" if t == 1 else "jacobian") + f"/T{t}"


def edit(path, before, after):
    text = path.read_text(encoding="utf8")
    if text.count(before) != 1:
        raise ValueError(f"Archive version mismatch in {path}: {before}")
    text = text.replace(before, after)
    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf8")


def configure(work, order, seed, joint, reuse):
    """只改独立工作副本。训练、建库、评测均按同一份任务清单找数据。"""
    runs = work / "runs"
    selected = f"cl{order}"
    with (runs / selected / "manifest.csv").open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    groups = [sorted(x["clip"] for x in rows if x["task"] == f"T{i}") for i in range(1, 8)]
    if not all(groups) or len({x for group in groups for x in group}) != 40:
        raise ValueError("Expected seven nonempty groups containing 40 distinct clips")
    if order != 38:
        scorer = runs / "cl38/score38.py"
        edit(scorer, "ROOT = Path(__file__).resolve().parent",
             f"ROOT = Path(__file__).resolve().parent.parent / '{selected}'")
        edit(scorer, "(12, 4, 2, 3, 8, 5, 6)", str(tuple(map(len, groups))))
    if joint:
        # 联合训练保留同一个回放池。第一个 64 步预热由原代码完成，
        # 每经过 500 次更新再采集 64 步，共补齐六段重新预热的预算。
        edit(runs / "cl33/continual/src/blinkmimic/train.py",
             "    step_acc += 1.0 / args.utd",
             "    if it > 0 and it % 500 == 0:\n"
             "        collect(args.warmup_steps, stats)\n"
             "    step_acc += 1.0 / args.utd")
        return

    if seed:
        edit(runs / selected / "jacobian_src/src/blinkmimic/train.py",
             'prior["seed"]==args.seed==0', f'prior["seed"]==args.seed=={seed}')
    build = runs / "cl76/build76.py"
    score = runs / "cl87/score87.py"
    if order != 38:
        edit(build, "R/'cl38/jacobian_src/src'", f"R/'{selected}/jacobian_src/src'")
        edit(runs / "cl47/stream47.py", "C=R/'cl38'", f"C=R/'{selected}'")
        edit(runs / "cl46/boundary_patch46.py", 'C = RUNS / "cl38"', f'C = RUNS / "{selected}"')
        packet = runs / "cl39/packet.py"
        edit(packet, "C=R.parent/'cl38'", f"C=R.parent/'{selected}'")
        edit(packet, "assert len(m.names)==6 and all(n.startswith('fallAndGetUp') for n in m.names)",
             f"assert sorted(m.names)=={groups[-1]!r}")
        edit(score, "path=R/'cl38/jacobian/T7/last.pt'", f"path=R/'{selected}/jacobian/T7/last.pt'")
        if reuse:
            # 原始 seed 0 的共同前缀有两种路径名。只接受归档明确列出的别名，
            # 且当前工作副本的权重必须与归档中该别名对应的 SHA-256 一致。
            edit(build, "def joint(t):", """def valid_parent(path, t):
    expected=ck(t).resolve()
    if path==expected:return True
    root=R.parent
    name=expected.parent.relative_to(root).as_posix()
    alias=json.loads((root/'verified_prefixes.json').read_text()).get(name)
    return (alias is not None and path==(root/alias['name']/'last.pt').resolve()
            and b.sha(expected)==alias['sha256'])
def joint(t):""")
            old = "Path(str(Path(base['args']['resume'])).replace('<PGG_ARCHIVE_ROOT>/cl-archi/runs/',str(R)+'/',1)).resolve()"
            edit(build, old + "==ck(t-1).resolve()", f"valid_parent({old},t-1)")
    if not (reuse and order == 38):
        # 新模型有自己的 QDA 路由。保留同一份清单、全部有效步、四副本一致性检查。
        edit(score, "assert counts==EXPECTED[route],(route,counts,EXPECTED[route])",
             "assert sum(counts)==1764400 and sum(counts)==int(valid.sum())")
        edit(score, "assert signature==EXPECTED_CLIP_HASH,signature",
             "assert len(pred)==40 and sum(map(sum,pred.values()))==sum(counts)")


def run(work, src, gpu, args, log, **flags):
    cmd = [sys.executable, "-B", "-u", *map(str, args)]
    env = os.environ.copy()
    for key in ("PYTHONOPTIMIZE", "BM_EVAL_FD", "MODE34", "COEF34", "JAC_COEF", "JAC_EPS",
                "MOMENTS35", "LOCAL36", "CONTROL35"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(src), OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=gpu,
               **{k: str(v) for k, v in flags.items()})
    log.parent.mkdir(parents=True, exist_ok=True)
    print("Run", *cmd, "->", log, flush=True)
    with log.open("ab") as stream:
        status = subprocess.run(cmd, cwd=work / "runs", env=env, stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError(f"Exit {status.returncode}. See {log}")


def arguments(cfg):
    args = ["-m", "blinkmimic.train"]
    for key, value in cfg.items():
        if value is None or value is False:
            continue
        args.append("--" + key)
        if value is not True:
            args.append(str(value))
    return args


def verify_stage(folder, cfg, t):
    if read(folder / "args.json") != cfg:
        raise ValueError(f"Training configuration mismatch at {folder}")
    with (folder / "train_log.csv").open(encoding="utf8") as fp:
        row = list(csv.DictReader(fp))[-1]
    if (int(row["iteration"]), int(row["sim_steps"])) != (500 * t, STEPS_PER_STAGE * t):
        raise ValueError(f"Training budget mismatch at {folder}")
    if t < 7:
        for name in MEMORY:
            base = folder / "mem" / name
            meta = read(base.with_suffix(".json"))
            if meta["stage"] != t or meta["sha256"] != sha(base.with_suffix(".npz")):
                raise ValueError(f"Invalid statistics at {base}")
    return sha(folder / "last.pt")


def train_stage(work, order, gpu, folder, cfg, prev, t):
    runs = work / "runs"
    src = runs / (f"cl{order}/jacobian_src/src" if prev else "cl33/continual/src")
    flags = {}
    if prev:
        flags.update(MODE34="transfer", COEF34="0.5", CONTROL35="fixed", JAC_COEF="0.18",
                     JAC_EPS="0.03", MOMENTS35=prev / "mem/joint.npz", LOCAL36=prev / "mem/recover.npz")
    run(work, src, gpu, arguments(cfg), folder / "train.log", **flags)
    if t < 7:
        scorer = "cl101/score_stage.py" if order == 101 else f"cl{order}/score{order}.py"
        args = [scorer, "--run_dir", folder, "--iteration", 500 * t, "--reps", 4,
                "--motion_dir", cfg["motion_dir"], "--output", folder / "current.json",
                "--mem_out", folder / "mem"]
        if prev:
            args += ["--mem_in", prev / "mem"]
        run(work, runs / "cl33/stock/src", gpu, args, folder / "current.log")


def preserve_incomplete(path):
    if path.exists():
        dest = path.with_name(f"{path.name}.incomplete-{time.time_ns()}")
        print(f"Keeping interrupted stage in {dest}", flush=True)
        path.rename(dest)



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--order", type=int, choices=ORDERS, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--mode", choices=("sequential", "joint"), required=True)
    cli.add_argument("--gpu", default="0")
    cli.add_argument("--fresh", action="store_true", help="即使训练种子为 0 也从头开始训练")
    cli.add_argument("--plan", action="store_true", help="只检查训练配置并打印计划，不写文件，不使用 GPU")
    opts = cli.parse_args()
    archive, work = opts.archive.resolve(), opts.work.resolve()
    n, seed = opts.order, opts.seed
    if not __debug__ or seed < 0 or seed >= 2**63 or work == archive or archive in work.parents:
        cli.error("Use assertions, a nonnegative training seed and a separate work directory outside the archive.")
    joint = opts.mode == "joint"
    reuse = not joint and not seed and not opts.fresh
    archived_bank = reuse and n == 38
    index = read(archive / "audit/server_files.json")
    shared = read(archive / "rebuild/shared_stages.json")
    identity = dict(order=n, mode=opts.mode, seed=seed, reuse_archive=reuse,
                    archive_index_sha256=sha(archive / "audit/server_files.json"),
                    iterations=3500, sim_steps=7 * STEPS_PER_STAGE, train_clips=40)
    print(json.dumps(identity), flush=True)
    if not opts.plan:
        marker = work / "training_plan.json"
        if not work.exists():
            subprocess.run([sys.executable, "-B", archive / "prepare.py", work, "train"], check=True)
            configure(work, n, seed, joint, reuse)
            if reuse and n != 38:
                prefixes = {k: dict(name=v, sha256=index[f"rebuild/{v}/last.pt"]["sha256"])
                            for k, v in shared.items() if k.startswith(f"runs/cl{n}/")}
                save(work / "verified_prefixes.json", prefixes)
            save(marker, identity)
        elif not marker.is_file() or read(marker) != identity:
            raise RuntimeError(f"Choose a new work directory, existing training plan does not match: {work}")

    def copy(key, target):
        if key not in index or archive not in (archive / key).resolve().parents:
            raise ValueError(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive / key, target)
        if sha(target) != index[key].get("bundle_sha256", index[key]["sha256"]):
            raise ValueError(f"Corrupt copy of {key}")

    previous = None
    checkpoints = {}
    for t in ([7] if joint or archived_bank else range(1, 8)):
        name = stage(n, 1 if joint else t)
        ref = shared.get(name, name)
        src = ref if t == 7 and not joint else f"rebuild/{ref}"
        folder = work / ("runs/joint" if joint else name)
        if sha(archive / src / "args.json") != index[src + "/args.json"].get(
                "bundle_sha256", index[src + "/args.json"]["sha256"]):
            raise ValueError(f"Corrupt training configuration at {src}")
        cfg = read(archive / src / "args.json")
        if (cfg["iterations"], cfg["num_envs"], cfg["utd"], cfg["warmup_steps"], cfg["seed"]) != (
                500 if joint else 500*t, 4096, 0.4, 64, 0):
            raise ValueError(f"Unexpected archived training budget at {src}")
        if not reuse:
            motion = work / ("data/lafan1_g1" if joint else f"runs/cl{n}/tasks/T{t}")
            cfg.update(seed=seed, iterations=500*t, motion_dir=str(motion), log_dir=str(folder),
                       resume=str(previous / "last.pt") if previous else None)
        print("Restore" if reuse else "Train", folder, "iterations:", cfg["iterations"], flush=True)
        if not opts.plan:
            done = folder / "stage_done.json"
            if not done.is_file():
                preserve_incomplete(folder)
                if reuse:
                    for filename in ("args.json", "last.pt"):
                        copy(f"{src}/{filename}", folder / filename)
                    copy(f"rebuild/{ref}/train_log.csv", folder / "train_log.csv")
                    if t < 7:
                        for key in MEMORY:
                            for ext in ("npz", "json"):
                                copy(f"{src}/mem/{key}.{ext}", folder / f"mem/{key}.{ext}")
                else:
                    train_stage(work, n, opts.gpu, folder, cfg, previous, t)
            weight = verify_stage(folder, cfg, t)
            info = dict(sha256=weight, source=src if reuse else "trained", iteration=t*500)
            if done.is_file() and read(done) != info:
                raise ValueError(f"Existing checkpoint changed at {folder}")
            if not done.is_file():
                save(done, info)
            checkpoints[f"T{t}" if not joint else "joint"] = weight
        previous = folder

    if not joint:
        bank = work / "runs/cl76/rolling"
        print("Restore" if archived_bank else "Build", "six corrections ->", bank, flush=True)
        if not opts.plan:
            done = bank / "bank_done.json"
            if not done.is_file():
                preserve_incomplete(bank)
                if archived_bank:
                    for filename in ("last.pt", "ledger.json"):
                        copy(f"runs/cl76/rolling/{filename}", bank / filename)
                else:
                    run(work, work / f"runs/cl{n}/jacobian_src/src", opts.gpu,
                        ["cl76/build76.py", "rolling"], work / "logs/rolling.log")
            ledger = read(bank / "ledger.json")
            weight = sha(bank / "last.pt")
            if (len(ledger) != 6 or ledger[-1]["origins"] != list(range(1, 7))
                    or ledger[-1]["base_sha"] != checkpoints["T7"] or ledger[-1]["sha256"] != weight):
                raise ValueError(f"Bank and T7 checkpoint do not match in {bank}")
            if done.is_file() and read(done)["sha256"] != weight:
                raise ValueError(f"Existing bank changed at {bank}")
            if not done.is_file():
                save(done, dict(sha256=weight))
            checkpoints["rolling"] = weight
    if not opts.plan:
        save(work / "train_done.json", dict(**identity, checkpoints=checkpoints))


if __name__ == "__main__":
    main()
