"""PGG 论文补实验串行入口。默认预览任务，显式 --run 才执行。各项用途和指标见 tasks.json。"""
import argparse
import contextlib
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
LIB = ROOT / "lib"
PY = [sys.executable, "-B", "-u"]
ARCHIVE = ROOT/"inputs" if (ROOT/"inputs/audit/server_files.json").is_file() else ROOT.parent/"PGG_CL87_CL114"
EXTRA = {"gain", "extra", "heldout", "priority"}
GPU_SCOPES = {"pilot", "matrix", "joint", "heldout"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(p)


def validate(cfg):
    if sorted(cfg["orders"]) != [38, 48, 53, 63, 101]:
        raise ValueError("正式实验要求五种指定顺序")
    seeds = cfg["seeds"]
    if len(set(seeds)) != len(seeds) or len(seeds) < 3 or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("需要至少三个不同的非负训练种子")
    if cfg["pilot"] != [38, 0] or 0 not in seeds:
        raise ValueError("先用归档 CL38/seed0，并在正式统计中仅计一次")
    if not 1 <= cfg["humantracker_batch"] <= 2500:
        raise ValueError("HumanTracker 批大小无效")
    ids = set()
    for t in cfg["tasks"]:
        if t["id"] in ids or not re.fullmatch("[0-9]{2}", t["id"]):
            raise ValueError(t["id"])
        ids.add(t["id"])
        if t["scope"] not in GPU_SCOPES | {"offline", "summary"}:
            raise ValueError(t["scope"])
        if bool(t.get("methods")) != (t["scope"] in GPU_SCOPES):
            raise ValueError(t["id"])
        if any(not re.fullmatch("[a-z0-9_]+", m) for m in t.get("methods", [])):
            raise ValueError(t["id"])
        for key in ("title", "metrics", "paper"):
            if not t[key]:
                raise ValueError(key)


def select(cfg, args):
    tasks = cfg["tasks"]
    ids = [t["id"] for t in tasks]
    if args.first_four:
        chosen = {"01", "02", "03", "04"}
    elif args.offline:
        chosen = {t["id"] for t in tasks if t["scope"] == "offline"}
    elif args.only:
        chosen = {x.strip().zfill(2) for x in args.only.split(",")}
    else:
        i = ids.index(args.start.zfill(2)) if args.start else 0
        j = ids.index(args.until.zfill(2)) + 1 if args.until else len(ids)
        chosen = set(ids[i:j])
    if not chosen or chosen - set(ids):
        raise ValueError(f"检查任务编号 {sorted(chosen)}")
    return [t for t in tasks if t["id"] in chosen]


def evaluations(cfg, task):
    scope = task["scope"]
    if scope not in GPU_SCOPES:
        return
    cells = [cfg["pilot"]] if scope == "pilot" else itertools.product(cfg["orders"], cfg["seeds"])
    seen_joint = set()
    for order, seed in cells:
        for method in task["methods"]:
            if method == "joint":
                if seed in seen_joint:
                    continue
                seen_joint.add(seed)
            yield (38 if method == "joint" else order, seed, method, scope == "heldout")


def groups(cfg):
    return sorted({m for t in cfg["tasks"] if t["scope"] in ("matrix", "joint") for m in t["methods"]})


@contextlib.contextmanager
def lock(out):
    """进程退出即释放操作系统文件锁，避免两份队列同时写同一目录。"""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".queue.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError(f"另一串行队列正在使用 {out}") from e
        yield


class Queue:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.out, self.archive = args.out, args.archive
        self.prepared = set()
        self.env = os.environ.copy()
        self.env.pop("PYTHONOPTIMIZE", None)
        self.env.pop("PYTHONPATH", None)
        self.env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES=args.gpu,
                        OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")

    def launch(self, key, cmd):
        logfile = self.out / "logs" / (key + ".log")
        logfile.parent.mkdir(parents=True, exist_ok=True)
        cmd = list(map(str, PY + cmd))
        print(f"  {key}  →  {logfile}", flush=True)
        with logfile.open("a", encoding="utf-8") as f:
            f.write("\n" + time.strftime("%Y-%m-%d %H:%M:%S") + " " + json.dumps(cmd, ensure_ascii=False) + "\n")
            f.flush()
            status = subprocess.run(cmd, cwd=ROOT, env=self.env, stdout=f, stderr=subprocess.STDOUT)
        if status.returncode:
            with logfile.open("rb") as f:
                f.seek(max(0, logfile.stat().st_size - 2800))
                print(f.read().decode("utf8", "replace"), file=sys.stderr)
            raise RuntimeError(f"{key} 失败，退出码 {status.returncode}。详细日志 {logfile}")

    def evaluate(self, order, seed, method, held):
        a = self.args
        joint = method == "joint"
        tag = Path("joint" if joint else f"order{order}") / f"seed{seed}"
        work = self.out / "work" / tag
        prefix = Path("heldout") / tag if held else tag
        key = (prefix / method).as_posix()
        dest = self.out / (key + ".json")
        receipt = self.out / "receipts" / (key + ".json")
        paired = method in ("gain_accuracy", "true_gate")
        if held and (not a.humantracker or not (a.humantracker / "official_test.json").is_file()):
            raise FileNotFoundError("任务 12 需要 --humantracker /路径/humantracker_sources，含 official_test.json 与 test/。前面结果已保留。")
        if tag not in self.prepared:
            self.launch((tag / "prepare").as_posix(), [
                LIB/"train_matrix.py", "--archive", self.archive, "--work", work, "--order", order,
                "--seed", seed, "--gpu", a.gpu, "--mode", "joint" if joint else "sequential"])
            self.prepared.add(tag)
        ident = dict(key=key, train=digest(work/"train_done.json"),
                     graph=not (a.no_graph or paired), scripts={p: digest(LIB/p) for p in (
                         ["evaluate.py", "controller.py"] + (["true_gain.py"] if paired else []) +
                         (["heldout.py"] if held else []))})
        if held:
            ident.update(batch=self.cfg["humantracker_batch"], index=digest(ROOT/"manifests/humantracker.json"))
        files = [dest] + ([dest.with_suffix(".blocks.csv")] if paired else [])
        if receipt.is_file():
            saved = read(receipt)
            if saved["identity"] != ident or not all(p.is_file() and digest(p) == saved["sha"][p.name] for p in files):
                raise ValueError(f"代码、权重、参数或结果已变化，请用新的 --out 目录。{key}")
            print(f"  已验证，跳过 {key}", flush=True)
            return
        cmd = [LIB/"evaluate.py", "--work", work, "--order", order, "--seed", seed,
               "--method", method, "--output", dest]
        if held:
            cmd += ["--humantracker", a.humantracker, "--batch", self.cfg["humantracker_batch"]]
        if a.no_graph:
            cmd.append("--no-graph")
        self.launch(key, cmd)
        report = read(dest)
        assert report["method"] == method and report["seed"] == seed
        assert report["total"] == (2500 if held else 160)
        write(receipt, dict(identity=ident, sha={p.name:digest(p) for p in files}))
        print(f"  严格通过 {report['strict_pass']}/{report['total']}，完成度 {report['completion']:.2%}", flush=True)

    def report(self, action):
        cmd = [LIB / ("supplement.py" if action in EXTRA else "report.py"),
               "--archive", self.archive, "--results", self.out, "--action", action]
        if action in EXTRA or action in ("summary", "routes", "oracle"):
            cmd += ["--seeds", ",".join(map(str, self.cfg["seeds"]))]
        if action == "summary":
            cmd += ["--methods", ",".join(groups(self.cfg)), "--require-complete"]
        self.launch("reports/"+action, cmd)

    def run(self, tasks):
        status = self.out / "queue.json"
        progress = dict(tasks=[t["id"] for t in tasks], finished=[], state="running")
        try:
            for task in tasks:
                progress.update(current=task["id"], started=time.time())
                write(status, progress)
                print(f"\n[{task['id']}] {task['title']}  {task['metrics']}", flush=True)
                for cell in evaluations(self.cfg, task):
                    self.evaluate(*cell)
                for action in task.get("reports", []):
                    self.report(action)
                if task["id"] == "04":
                    self.report("priority")
                progress["finished"].append(task["id"])
                write(status, progress)
            if "04" not in progress["finished"] and any(
                    t["id"] in {"01","02","03","05","11"} for t in tasks):
                self.report("priority")
        except BaseException as exc:
            write(status, dict(**progress, error=str(exc), stopped=time.time()) | {"state":"stopped"})
            raise
        progress.update(state="complete", current=None, ended=time.time())
        write(status, progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="执行选中的任务")
    mode.add_argument("--plan", action="store_true", help="只预览，不加载 GPU")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--first-four", action="store_true", help="按任务表运行 01–04")
    subset.add_argument("--only", help="指定任务 ID，如 02,09,10。执行顺序仍以任务表为准")
    subset.add_argument("--offline", action="store_true", help="只读取日志，包括 02、09、10")
    parser.add_argument("--from", dest="start", help="起始任务，含此任务")
    parser.add_argument("--until", help="末尾任务，含此任务")
    parser.add_argument("--tasks", type=Path, default=ROOT/"tasks.json")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    parser.add_argument("--gpu", default="0", help="一张 GPU 的物理编号")
    parser.add_argument("--humantracker", type=Path, default=os.getenv("HUMANTRACKER_ROOT"))
    parser.add_argument("--no-graph", action="store_true", help="调试，禁用评测外层 CUDA Graph")
    a = parser.parse_args()
    if not __debug__ or sys.version_info < (3,11):
        parser.error("使用 Python 3.11+，保留断言")
    if (a.start or a.until) and (a.first_four or a.only or a.offline):
        parser.error("区间选择与指定任务不能同时使用")
    if not a.gpu.isdigit():
        parser.error("--gpu 只接受单张显卡编号")
    a.archive, a.out = a.archive.resolve(), a.out.resolve()
    if a.humantracker:
        a.humantracker = a.humantracker.resolve()
    if a.out.is_relative_to(a.archive):
        parser.error("结果目录须在归档之外")
    cfg = read(a.tasks)
    validate(cfg)
    tasks = select(cfg, a)
    unique = set()
    for task in tasks:
        cells = set(evaluations(cfg, task))
        print(f"[{task['id']}] {task['title']}   {task['scope']}   新增组合 {len(cells-unique)}")
        print(f"     {task['paper']}  指标含{task['metrics']}")
        unique.update(cells)
    print(f"计划共 {len(unique)} 次不同评测，按列表串行。输出 {a.out}", flush=True)
    if not a.run:
        return
    if not (a.archive/"audit/server_files.json").is_file():
        parser.error(f"找不到论文归档，请指定 --archive。当前路径 {a.archive}")
    if unique and sys.platform != "linux":
        parser.error("仿真与训练使用论文 Linux CUDA 环境。当前机器可运行 --run --offline")
    with lock(a.out):
        Queue(a, cfg).run(tasks)
    print(f"已完成选中任务。报告目录 {a.out / 'reports'}")


if __name__ == "__main__":
    main()
