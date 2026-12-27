"""CL46 candidate creation and scoring, separate from admission decisions.

Run from runs/ with the one allocated device reserved via cl38/env.sh.
  python cl46/boundary_patch46.py build boundary 4
  python cl46/boundary_patch46.py score boundary 4 prefix
  python cl46/boundary_patch46.py score boundary 4 current
  python cl46/boundary_patch46.py build rebase 4
  python cl46/boundary_patch46.py score rebase 4 full
  python cl46/boundary_patch46.py build direct 5
  python cl46/boundary_patch46.py score direct 5 full

boundary: T5 -> T6. Rebase uses that compressed result and T7, never T5.
direct: T5 -> T7 offline comparator only. fresh: T6 -> T7 candidate.
The required integer is the target QDA class (1-based), independent of
teacher age. Full and target scores are post-hoc diagnostics only.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
C = RUNS / "cl38"
SHARED = RUNS / "cl43/shared"
sys.path[:0] = [str(C / "jacobian_src/src"), str(C), str(SHARED), str(RUNS / "cl39")]
RANK, BITS = 192, 6
MODES = {"boundary": (5, 6), "rebase": (6, 7), "direct": (5, 7), "fresh": (6, 7)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def folder(mode, target):
    return ROOT / f"patch46_{mode}_class{target}_{RANK}_{BITS}"


def stage(t):
    return C / ("common" if t == 1 else "jacobian") / f"T{t}"


def qda_stats(means, covs):
    s = torch.stack(covs)
    s = s + torch.diag(.03 * s.diagonal(dim1=1, dim2=2).mean(0).clamp_min(.0025))
    assert torch.linalg.cholesky_ex(s).info.sum() == 0
    return dict(m=torch.stack(means).float(), P=s.inverse().float(), ld=s.logdet().float())


def gate_at(end):
    """CL40 QDA fit up to end only. A future class would change the ridge."""
    ids = torch.cat((torch.arange(73), torch.arange(657, 730)))
    idx = ids + 990
    hi = torch.maximum(idx[:, None], idx[None, :])
    ix = hi * (hi + 1) // 2 + torch.minimum(idx[:, None], idx[None, :])
    a = b = 0.
    means, covs, inputs = [], [], []
    for t in range(1, end + 1):
        p = stage(t) / "mem/moments.npz"
        if t == 7 and not p.exists():
            # Recompute the last class from current T7 data and the T6 joint
            # summary. CL40 used the equivalent float32 precision round-trip
            # cached in CL39 last3; do not open a historical policy bundle.
            from packet import fit
            st = fit()
            assert torch.equal(st["ids"], ids)
            means.append(st["v"].double())
            # packet.fit stores the current Gaussian precision as Pn. Recover
            # its covariance once here. qda_stats applies the ridge and then
            # inverts the covariance to produce the scoring precision.
            covs.append(st["Pn"].double().inverse())
            inputs.append(dict(t=7, source="CL39 packet.fit", code_sha256=sha(RUNS / "cl39/packet.py"),
                               motion_sha256={f.name: sha(f) for f in sorted((C / "tasks/T7").glob("*.csv"))},
                               prior_sha256=sha(stage(6) / "mem/joint.npz")))
            break
        info = read(p.with_suffix(".json"))
        assert info["stage"] == t and info["sha256"] == sha(p)
        assert info["previous_sha256"] == (inputs[-1]["sha256"] if inputs else None)
        inputs.append(dict(t=t, sha256=info["sha256"], bytes=p.stat().st_size))
        with np.load(p, allow_pickle=False) as z:
            u = t * torch.from_numpy(z["mean"])[idx]
            v = t * torch.from_numpy(z["lower"])[ix]
        m = u - a
        means.append(m)
        covs.append(v - b - torch.outer(m, m))
        a, b = u, v
    assert len(means) == len(covs) == end
    return dict(ids=ids, stats=qda_stats(means, covs)), inputs


def recover(ck, unpack):
    """Transient effective teacher for recompression, no historical checkpoint."""
    assert len(ck["patches"]) == 1
    out = {k: v.float() for k, v in ck["pi"].items()}
    for key, item in ck["patches"][0].items():
        if "_norm." in key:
            out[key] = item.float()
            continue
        q, b = item
        if key in ck["maps"]:
            a, d = unpack(q, ck["maps"][key], ck["bits"])
            dw = d.bfloat16().float() @ a.bfloat16().float()
        else:
            dw = q.bfloat16().float()
        out[key + ".weight"] = out[key + ".weight"] + dw
        out[key + ".bias"] = out[key + ".bias"] + b.bfloat16().float()
    return dict(pi=out, args=ck["args"], iteration=ck["iteration"])


def symmetries(args):
    from blinkmimic.networks import Policy, policy_kwargs
    from blinkmimic.robot import get_robot
    from blinkmimic.tied31 import Tie
    pi = Policy(99, 730, 29, **policy_kwargs(args, get_robot("g1")))
    keys = {layer: key for key, layer in pi.named_modules()}
    return {keys[layer]: (i, si) for layer, i, si, _, _ in Tie(pi).layers}


@torch.no_grad()
def build(mode, target):
    import fold
    old_t, end = MODES[mode]
    assert 1 <= target <= old_t and (mode != "rebase" or target <= 5)
    dest = folder(mode, target)
    if (dest / "last.pt").exists():
        raise FileExistsError(dest)
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    base_path = stage(end) / "last.pt"
    basis = load(base_path)
    assert basis["iteration"] == end * 500
    if mode == "rebase":
        old_path = folder("boundary", target) / "last.pt"
        ck = load(old_path)
        assert ck["meta"]["target_class"] == target and ck["meta"]["mode"] == "boundary"
        old = recover(ck, fold.unpack)
    else:
        old_path = stage(old_t) / "last.pt"
        old = load(old_path)
    assert old["iteration"] == old_t * 500
    st, inputs = gate_at(end)
    sym = symmetries(basis["args"])
    trunk = {k: v.bfloat16() if k.startswith(("enc.", "dec.")) else v
             for k, v in basis["pi"].items()}
    patch = {k: v for k, v in old["pi"].items() if "_norm." in k and not k.endswith("count")}
    diag, maps, macs = [], {}, 0
    for key, x in fold.teachers(old_t, old):
        w, b = key + ".weight", key + ".bias"
        dw = old["pi"][w].cuda() - basis["pi"][w].cuda()
        db = old["pi"][b].cuda() - basis["pi"][b].cuda()
        y = F.linear(x, dw)
        if dw.size(0) <= 32:
            q = dw.cpu().half()
            yp = F.linear(x, q.cuda().float())
            macs += dw.numel()
        else:
            maps[key] = sym[key]
            q = fold.factor(dw, y.T @ y, RANK, maps[key], BITS)
            a, d = fold.unpack(q, maps[key], BITS)
            macs += a.numel() + d.numel()
            yp = F.linear(F.linear(x, a.cuda()), d.cuda())
        patch[key] = q, db.cpu().half()
        fraction = float(1 - (y - yp).square().sum() / y.square().sum().clamp_min(1e-20))
        diag.append(dict(layer=key, retained_output_energy=fraction))
    assert len(diag) == 10 and len(maps) == 8
    stats_path = stage(old_t) / "mem/joint.npz"
    torch.cuda.synchronize()
    meta = dict(name=dest.name, mode=mode, offline_only=mode == "direct", target_class=target,
                route_age=end-target, base_stage=end, teacher_stage=old_t, patch_count=1,
                teacher_kind="previous compressed effective weights" if mode == "rebase" else "EMA",
                rank=RANK, bits=BITS, calibration_samples=8192, calibration_stage=old_t,
                calibration_sha256=sha(stats_path), calibration_bytes=stats_path.stat().st_size,
                base_sha256=sha(base_path), teacher_sha256=sha(old_path), gate_inputs=inputs,
                base_bytes=fold.nbytes(trunk), patch_bytes=fold.nbytes(patch) + fold.nbytes(maps),
                patch_only_bytes=fold.nbytes(patch), maps_bytes=fold.nbytes(maps), gate_bytes=fold.nbytes(st),
                base_macs=sum(v.numel() for k, v in trunk.items() if k.endswith(".weight")),
                batch_patch_macs=macs, gate_matmul_macs=end * st["ids"].numel() ** 2,
                masked_batch_computes_slot_even_when_inactive=True, diag=diag,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), elapsed_s=time.monotonic()-t0,
                code_sha256={p.name: sha(p) for p in (Path(__file__), SHARED / "fold.py",
                                 SHARED / "shared.py", ROOT / "single_slot46.py", RUNS / "cl39/codec.py",
                                 C / "jacobian_src/src/blinkmimic/tied31.py")})
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "last.pt"
    args = dict(basis["args"], log_dir=str(dest))
    with path.open("xb") as f:
        torch.save(dict(pi=trunk, args=args, iteration=end*500, patches=[patch], maps=maps,
                        gate=st, bits=BITS, meta=meta), f)
    summary = dict(meta, bytes=path.stat().st_size, sha256=sha(path))
    (dest / "meta.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def install_scorer(ev, z, trace):
    from single_slot46 import SharedOne
    target = z["meta"]["target_class"]
    end = z["meta"]["base_stage"]

    class Routed(SharedOne):
        def __init__(self, pi, n, steps):
            super().__init__(pi, z, n, target)
            self.e = torch.zeros(end, n, device="cuda")
            self.log = torch.empty(steps, n, dtype=torch.bool, device="cuda")
            self.step = torch.zeros(1, dtype=torch.long, device="cuda")

        def __call__(self, h, g):
            q = g.index_select(1, self.ids)
            s = self.stats
            u = q[None] - s["m"][:, None]
            t = (((u @ s["P"]) * u).sum(-1) + s["ld"][:, None]) / (2 * q.size(1))
            self.e.mul_(.996).add_((t - t.amin(0)).clamp(max=1.))
            active = self.e.argmin(0) == target - 1
            self.log.index_copy_(0, self.step, active.unsqueeze(0))
            self.step.add_(1)
            gate, idx = active.bfloat16().unsqueeze(1), active.long()

            def norm(x, key):
                m, v = self.norm[key]
                shift = m.index_select(0, idx)
                scale = (v.index_select(0, idx) + 1e-4).sqrt()
                if x.ndim == 3:
                    shift, scale = shift[:, None], scale[:, None]
                return (x - shift) / scale

            lat = self.run(norm(g, "goal_norm"), "enc", gate).tanh()
            obs = norm(h, "obs_norm").flatten(1)
            action = self.run(torch.cat((lat, obs), 1), "dec", gate)
            pi = self.pi
            return action + (g[:, pi.ref_off:pi.ref_off+29] - pi.ref_q0) / pi.ref_alpha

    def simulate(env, motion, pi, k, hist, refs, graph):
        steps = int(motion.clip_len.max()) - 1
        policy = Routed(pi, len(refs), steps)
        result = ev.sc.simulate(env, motion, policy, k, hist, refs, graph)
        assert int(policy.step) == steps
        for i, name in enumerate(motion.names):
            x = policy.log[:int(motion.clip_len[i])-1, i::len(motion.names)]
            trace[name] = dict(active_fraction=float(x.float().mean()),
                               switches_per_replica=(x[1:] != x[:-1]).sum(0).tolist())
        return result
    ev.simulate = simulate


@torch.no_grad()
def score(mode, target, subset, repeat):
    import fold
    import score38 as ev
    out = folder(mode, target)
    path = out / "last.pt"
    info = read(out / "meta.json")
    assert info["sha256"] == sha(path)
    z = fold.restore(load(path))
    end = MODES[mode][1]
    assert (z["meta"]["base_stage"], z["meta"]["target_class"]) == (end, target)
    dest = out / (subset + (f"_r{repeat}" if repeat != 1 else "") + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    manifest_sha = None
    if subset == "current":
        motion = C / f"tasks/T{end}"
    elif subset == "full":
        assert end == 7, "Do not use future tasks for T6 diagnostics"
        motion = Path((C / "all_dir").read_text().strip())
    elif subset in ("prefix", "target"):
        if subset == "prefix":
            directory = ROOT / f"prefix_probe_v2/T{target}"
            motion = directory / "clips"
            manifest = directory / "manifest.json"
            manifest_sha = sha(manifest)
            rows = [r for r in read(manifest)["files"] if r["selected"]]
            expected = {r["clip"]: sha(motion / r["prefix_file"]) for r in rows}
            assert all((motion / r["prefix_file"]).stat().st_size == r["prefix_bytes"] for r in rows)
            baseline = ROOT / f"prefix_probe_v2_scores/T{target}/model_T{target}.json"
            assert read(baseline)["prefix_sentinel"]["manifest_sha256"] == manifest_sha
        else:
            motion = C / f"tasks/T{target}"
            with (C / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
                expected = {r["clip"]: r["sha256"] for r in csv.DictReader(f) if r["task"] == f"T{target}"}
        assert expected
        def check_input(args, folder, train_folder):
            assert Path(folder).resolve() == motion.resolve()
            assert {p.stem: sha(p) for p in motion.glob("*.csv")} == expected
            return expected
        ev.check_input = check_input
    else:
        raise ValueError(subset)
    trace = {}
    install_scorer(ev, z, trace)
    sys.argv = ["score38.py", "--run_dir", str(out), "--iteration", str(end*500),
                "--reps", "4", "--motion_dir", str(motion), "--output", str(dest)]
    torch.cuda.reset_peak_memory_stats()
    ev.main()
    report = read(dest)
    report["patch46"] = dict(mode=mode, subset=subset, target_class=target, route_age=end-target,
                             score_only_audit=subset in ("full", "target"), offline_only=mode=="direct",
                             meta_sha256=sha(out / "meta.json"), code_sha256=sha(__file__),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             prefix_manifest_sha256=manifest_sha, routing=trace)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "score"))
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("target", type=int)
    parser.add_argument("subset", choices=("prefix", "current", "target", "full"), nargs="?")
    parser.add_argument("--repeat", type=int, default=1)
    options = parser.parse_args()
    if options.action == "build":
        if options.subset is not None:
            parser.error("build takes no subset")
        build(options.mode, options.target)
    else:
        if options.subset is None or options.repeat < 1:
            parser.error("score requires a subset and positive repeat")
        score(options.mode, options.target, options.subset, options.repeat)
