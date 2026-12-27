"""一次只评测一套权重和一种调用方式。论文主表、正确编号、收益验证、同权重基线与消融。
输出 CL38 全身严格通过率、逐段副本、首次越界、完成度和修正使用情况。
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
INDEX = HERE.parent / "manifests/humantracker.json"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return path.read_text(encoding="utf-8-sig")


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf8")
    tmp.replace(path)


def setup(args):
    global torch, cl, ev, ctrl
    r = args.work / "runs"
    os.environ.update(PATCH_STEPS="8" if args.method == "return" else "32", DECISION_PERIOD="32")
    sys.path[:0] = [str(r / n) for n in ("cl87", "cl38", "cl33/stock/src")]
    import torch
    import score87 as cl
    import score38 as ev
    import controller as ctrl
    if not __debug__ or torch.cuda.device_count() != 1:
        raise RuntimeError("需要正常模式 Python 与一张可见 GPU")
    if args.method not in ctrl.METHODS:
        raise ValueError(args.method)
    cl.H = {"h8": 8, "h16": 16}.get(args.method, 32)
    cl.PATCH_STEPS = 8 if args.method == "return" else cl.H
    torch.backends.cuda.matmul.allow_tf32 = True
    ev.networks.AMP_DTYPE = torch.bfloat16
    if args.humantracker and args.method not in {"never", "always", "stay", "joint"}:
        raise ValueError("未见动作不能使用训练任务编号或调参")
    if args.method == "joint":
        base = model = r / "joint/last.pt"
    else:
        base, model = r / f"cl{args.order}/jacobian/T7/last.pt", r / "cl76/rolling/last.pt"
    done = json.loads(read(args.work / "train_done.json"))
    assert done["order"] == args.order and done["seed"] == args.seed
    ck = cl.fold.load(model)
    a = ck["args"]
    assert ck["iteration"] == 3500 and a["seed"] == args.seed
    assert a["goal_frames"] == a["hist"] == 10 and a["amp"] == "bf16"
    model_hash = sha(model)
    base_hash = sha(base) if base != model else model_hash
    wm = None
    if args.method != "joint":
        assert done["checkpoints"]["rolling"] == model_hash
        assert done["checkpoints"]["T7"] == base_hash == ck["meta"]["base_sha"]
        assert ck["meta"]["origins"] == list(range(1, 7))
        ck = cl.fold.restore(ck)
        if args.method in ctrl.PREDICT:
            wm, info = cl.load_wm()
            assert info["sha256"] == base_hash and float(info["gamma"]) == .99
    else:
        assert done["checkpoints"]["joint"] == model_hash
    manifest = r / f"cl{args.order}/manifest.csv"
    with manifest.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    tasks = {row["clip"]: int(row["task"][1:]) % 7 for row in rows}
    folder = args.work / "data/lafan1_g1"
    assert len(rows) == len(tasks) == 40 and set(tasks.values()) == set(range(7))
    assert {p.stem: sha(p) for p in folder.glob("*.csv")} == {row["clip"]: row["sha256"] for row in rows}
    meta = dict(method=args.method, order=None if args.method == "joint" else args.order,
                seed=args.seed, training_seed=args.seed, iteration=3500, checkpoint=str(model),
                weights_sha256=model_hash, base_sha256=base_hash, scorer_sha256=sha(ev.sc.__file__),
                manifest_sha256=sha(manifest), upstream_sha256=sha(ev.ht.__file__),
                controller_sha256=sha(ctrl.__file__), evaluation_sha256=sha(__file__),
                horizon=cl.H if wm is not None else None, decision_period=32 if wm is not None or
                args.method in ("reference", "true_gate") else 1, training_sim_steps=done["sim_steps"],
                imagined_patch_steps=cl.PATCH_STEPS if wm is not None else None, randomize=False,
                gpu=torch.cuda.get_device_name(), cuda_graph=not args.no_graph)
    return ck, wm, tasks, meta


def policy(a, weights, robot, mdp, motion):
    def widths(key):
        return tuple(int(v) for v in a[key].split(","))
    pi = ev.networks.Policy(mdp.obs_dim, motion.goal_dim(10), robot.num_joints, hist=10,
                            enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
                            **ev.networks.policy_kwargs(a, robot))
    state = {k: v for k, v in weights.items() if k not in {"cl.centers", "cl.radius2"}}
    pi.load_state_dict(state, strict=True)
    return pi.cuda().eval()


def summarize(rows):
    return dict(success_rate=sum(r["success"] for r in rows)/len(rows),
                completion=sum(r["completion"] for r in rows)/len(rows),
                nonfinite=sum(r["nonfinite"] for r in rows))


def evaluate(args, bundle, held=None):
    began = time.monotonic()
    ck, wm, tasks, meta = bundle
    dev = "cuda:0"
    torch.manual_seed(0)
    robot = ev.get_robot("g1")
    model = ev.mujoco.MjModel.from_xml_path(robot.mjcf_path)
    assert (model.nq, model.nv) == (36, 35)
    assert [model.joint(i).name for i in range(1, model.njnt)] == list(robot.joint_names)
    assert list(ev.ht.KPT_NAMES) == list(robot.tracked_bodies)
    kin = ev.Kinematics(robot, dev)
    if held is None:
        motion = ev.MotionLib.from_dir(str(args.work / "data/lafan1_g1"), robot, kin, dev)
        names = motion.names
        assert sorted(names) == sorted(tasks)
        reps, score, reasons = 4, ev.score, ev.add_reasons
    else:
        from heldout import load_batch, stored_score
        motion = load_batch(args.humantracker, held, kin, robot, ev, dev)
        names = [r["path"] for r in held]
        reps = 1
        score, reasons = stored_score(ev.sc)
    mdp = ev.MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
                 ev.XiLayout(robot, dev).dim, robot.sensing)
    pi = policy(ck["args"], ck["pi"], robot, mdp, motion)
    count = len(names)
    refs = torch.arange(count, device=dev).repeat(reps)
    env = ev.TrackingSim(ev.make_sim(robot), len(refs), robot, motion, mdp, dev, eval_mode=True, randomize=False)
    graph = not args.no_graph
    extra = {}
    if args.method == "joint":
        states, norm = ev.simulate(env, motion, pi, 10, 10, refs, graph)
    else:
        labels = refs.new_tensor([tasks[n] for n in names])[refs] if args.method == "task_id" else None
        runner = ctrl.controller_type(cl)(args.method, pi, ck, wm, env, .99, refs, labels)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(43543)
            runner.error = 0
            n = max(7, len(refs))
            idx = torch.arange(n, device=dev) % (runner.m + 1)
            for side, width in (("enc", 730), ("dec", 1022)):
                runner.run(torch.randn(n, width, device=dev), side, idx, True)
            extra["max_block_error"] = runner.error
            runner.padded.zero_()
        if args.method in ("gain_accuracy", "true_gate"):
            import true_gain
            capture = {}
            states, norm = true_gain.simulate(
                env, motion, pi, 10, 10, refs, graph, gate=runner, mode=args.method, capture=capture)
        else:
            states, norm = cl.simulate_blocks(env, motion, runner, 10, 10, refs, graph)
        extra.update(ctrl.trace_metrics(runner, names))
        if held is None:
            assert extra["all_valid"]["steps"] == 1764400
        if args.method in ("no_xi", "stay"):
            extra["normalized_xi_max_abs"] = float(env.layout.normalize(env.xi).abs().max())
    series, audit = score(states, refs, motion, kin, model)
    assert len(series) == len(refs) and bool(env.done_eval.all())
    per_clip = {}
    for j, (name, frames) in enumerate(zip(names, motion.clip_len.tolist())):
        rows = series[j::count]
        per_clip[name] = dict(**summarize(rows), frames=frames, replicas=rows)
        if held is not None:
            per_clip[name]["category"] = held[j]["category"]
            per_clip[name]["official_success"] = bool(rows[0]["completion"] >= 1.)
    report = dict(**meta, **extra, **summarize(series), params=sum(p.numel() for p in pi.parameters()),
                  clips=count, reps=reps, audit=audit, per_clip=per_clip,
                  strict_pass=sum(r["success"] for r in series), total=len(series),
                  rule="G1 50Hz HumanTracker whole_body, initial alignment, local dz 0.25 m, pelvis angle 1 rad, "
                       "nonfinite or any failed frame including the final frame fails. Equal clip/replica weights.")
    reasons(report, series, states, refs, motion, model)
    if args.method in ("gain_accuracy", "true_gate"):
        report["cuda_graph"] = False
        report["paired"] = true_gain.summarize(report, capture, args.output.with_suffix(".blocks.csv"))
    for row, fail, reward in zip(series, env.failed_eval.cpu().tolist(), norm):
        row.update(native_pass_same_rollout=not fail, native_norm_return=reward)
    report.update(native_pass=sum(r["native_pass_same_rollout"] for r in series),
                  native_norm_return=sum(norm)/len(series), elapsed_s=time.monotonic()-began)
    print(args.method, "strict", report["strict_pass"], "/", len(series), "completion", report["completion"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--humantracker", type=Path)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--no-graph", action="store_true")
    args = p.parse_args()
    args.work = args.work.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bundle = setup(args)
    with torch.no_grad():
        if args.humantracker:
            from heldout import run
            result = run(args, bundle, INDEX, evaluate, sha, save, ev)
        else:
            result = evaluate(args, bundle)
    save(args.output, result)


if __name__ == "__main__":
    main()

