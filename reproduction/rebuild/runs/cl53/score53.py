"""LAFAN1 task-boundary and final evaluation using the original CL33 scorer.

For intermediate 500-iteration stages only the current motion directory may be loaded.
--mem_out collects compressed statistics from the same rollout, before publishing scores.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cl33"))
import score as sc
from score import (mujoco, networks, XiLayout, TrackingSim, make_sim, Kinematics,
                   MDP, MotionLib, get_robot, ht, simulate, score, add_reasons)


def check_input(args, folder, train_folder):
    stage = args.iteration // 500
    if args.stage is not None:
        assert int(args.stage.lstrip("T")) == stage
    current = (ROOT / "tasks" / f"T{stage}").resolve()
    full = Path((ROOT / "all_dir").read_text().strip()).resolve()
    target = Path(folder).resolve()
    train = Path(train_folder).resolve()
    assert train == current, (stage, train)
    assert target == train or (stage == 7 and target == full), (target, train)
    if target == full:
        assert args.mem_out is None and args.mem_in is None
        from verify53 import check_seal
        check_seal(7)
        assert args.run_dir.resolve() == (ROOT / 'jacobian/T7').resolve()
    if args.mem_out:
        assert target == current and (args.mem_in is None) == (stage == 1)
    else:
        assert args.mem_in is None
    with (ROOT / "manifest.csv").open() as f:
        files = {r["clip"]: r["sha256"] for r in csv.DictReader(f)
                 if target == full or r["task"] == f"T{stage}"}
    assert len(files) == (40 if target == full else (12, 4, 2, 5, 3, 6, 8)[stage - 1])
    actual = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in target.glob("*.csv")}
    assert files == actual, folder
    return files


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--motion_dir")
    parser.add_argument("--no_graph", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage")
    parser.add_argument("--mem_out", "--memory_out", "--memory_dir", "--outdir", "--collect", type=Path)
    parser.add_argument("--mem_in", "--memory_in", "--previous", "--previous_memory", "--prev_mem", type=Path)
    args = parser.parse_args()
    t0 = time.monotonic()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda:0"
    model_path = args.run_dir / "last.pt"
    assert args.iteration in range(500, 3501, 500) and model_path.exists()
    assert args.reps==4 and not args.no_graph
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    assert ck["iteration"] == args.iteration and args.reps > 0
    a = ck["args"]
    robot = get_robot("g1")
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    assert (model.nq, model.nv) == (36, 35)
    assert [model.joint(i).name for i in range(1, model.njnt)] == list(robot.joint_names)
    assert list(ht.KPT_NAMES) == list(robot.tracked_bodies)
    kin = Kinematics(robot, dev)
    folder = args.motion_dir or a.get("motion_dir") or robot.motion_dir
    files = check_input(args, folder, a["motion_dir"])
    motion = MotionLib.from_dir(str(folder), robot, kin, dev)
    assert sorted(motion.names) == sorted(files)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
              XiLayout(robot, dev).dim, robot.sensing)
    k, hist = a["goal_frames"], a["hist"]
    assert k == hist == 10 and a["amp"] == "bf16"
    networks.AMP_DTYPE = torch.bfloat16 if a.get("amp") == "bf16" else None
    def widths(key):
        return tuple(int(x) for x in a.get(key, "2048,1024,512,256").split(","))
    pi = networks.Policy(mdp.obs_dim, motion.goal_dim(k), robot.num_joints, hist=hist,
                         enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
                         **networks.policy_kwargs(a, robot))
    # CL21 ft and base have two registered, inactive buffers, no adapter slots.
    state = ck["pi"]
    if "pi_spec" in a:
        assert a["pi_spec"]["kind"] == "continual" and a["pi_spec"]["mode"] in ("base", "ft")
        assert {k for k in state if k.startswith("cl.")} == {"cl.centers", "cl.radius2"}
        state = {k:v for k,v in state.items() if k not in {"cl.centers", "cl.radius2"}}
    pi.load_state_dict(state, strict=True)
    pi.to(dev).eval()
    count = len(motion.names)
    refs = torch.arange(count, device=dev).repeat(args.reps)
    env = TrackingSim(make_sim(robot), len(refs), robot, motion, mdp, dev, eval_mode=True, randomize=False)
    print(f"Strict: {count} clips x {args.reps} replicas, {model_path}", flush=True)
    states,norm = simulate(env, motion, pi, k, hist, refs, not args.no_graph)
    print(f"Rollout ready at {time.monotonic()-t0:.1f}s, scoring...", flush=True)
    series, audit = score(states, refs, motion, kin, model)
    def summarize(rows):
        return {"success_rate": sum(r["success"] for r in rows) / len(rows),
                "completion": sum(r["completion"] for r in rows) / len(rows),
                "nonfinite": sum(r["nonfinite"] for r in rows)}
    per_clip = {}
    for j, (name, frames) in enumerate(zip(motion.names, motion.clip_len.tolist())):
        rows = series[j::count]
        per_clip[name] = dict(**summarize(rows), frames=frames, replicas=rows)
    metrics = summarize(series)
    report = dict(**metrics, params=sum(p.numel() for p in pi.parameters()), iteration=ck["iteration"], checkpoint=str(model_path.resolve()),
                  motion_dir=str(Path(folder).resolve()), clips=count, reps=args.reps, cuda_graph=not args.no_graph,
                  rule="HumanTracker whole_body on G1 LAFAN1 50Hz in BlinkMimic, initial alignment. "
                       "Any local |dz| > 0.25m at pelvis, ankles or wrists, pelvis angle > 1 rad, "
                       "or nonfinite state fails. Success requires all frames incl. the last. "
                       "Completion = first violating frame (1-based) / frames or 1. Equal clip/replica weights.",
                  upstream_sha256=hashlib.sha256(Path(ht.__file__).read_bytes()).hexdigest(),
                  audit=audit, elapsed_s=time.monotonic()-t0, per_clip=per_clip)
    add_reasons(report, series, states, refs, motion, model)
    assert bool(env.done_eval.all()) and env.failed_eval.numel()==len(series)
    for j,fail in enumerate(env.failed_eval.cpu().tolist()):
        assert int(refs[j])==j%count and series[j] is per_clip[motion.names[j%count]]["replicas"][j//count]
        series[j]["native_pass_same_rollout"]=not fail
        series[j]["native_norm_return"]=norm[j]
    report["native_pass"]=sum(r["native_pass_same_rollout"] for r in series)
    report["native_norm_return"]=sum(norm)/len(norm)
    report["native_n_failed"]=(len(norm)-report["native_pass"])/args.reps
    report["weights_sha256"]=hashlib.sha256(model_path.read_bytes()).hexdigest()
    report["strict_pass"] = sum(r["success"] for r in series)
    report["total"] = len(series)
    report["scorer_sha256"] = hashlib.sha256(Path(sc.__file__).read_bytes()).hexdigest()
    report["wrapper_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["manifest_sha256"] = hashlib.sha256((ROOT / "manifest.csv").read_bytes()).hexdigest()
    if args.mem_out:
        import memory53 as memory38
        report["memory"] = memory38.collect(sc, states, refs, motion, kin, pi, args.mem_out,
                                            args.iteration // 500, args.mem_in, model_path)
    print("Strict", report["strict_pass"], len(series), flush=True)
    print("Native",report["native_pass"],len(norm),report["native_norm_return"],flush=True)
    output = args.output or (args.run_dir / "strict.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    print(metrics, audit, f"{report['elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
