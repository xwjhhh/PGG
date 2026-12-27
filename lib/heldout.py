"""未见动作泛化。HumanTracker 官方测试集，按片段及类别报告严格通过率、完成度。
额外列出官方 length_ratio >= 1 的通过率，避免把末帧越界算成全身严格通过。
"""
from collections import defaultdict
import gc
import inspect
import json
from pathlib import Path


def check_index(root, index, sha, verify_data=True):
    data = json.loads(index.read_text(encoding="utf-8-sig"))
    rows = data["clips"]
    assert len(rows) == len({r["path"] for r in rows}) == 2500
    assert all(len(r["sha256"]) == 64 and r["frames"] > 1 for r in rows)
    if verify_data and sha(root / "official_test.json") != data["manifest_sha256"]:
        raise ValueError(f"不是预登记的官方测试清单 {root}")
    for row in rows:
        file = root / "test" / row["path"]
        assert file.resolve().is_relative_to((root / "test").resolve())
        if verify_data and sha(file) != row["sha256"]:
            raise ValueError(f"HumanTracker 测试文件与清单不同 {file}")
    return data


def load_batch(root, rows, kin, robot, ev, dev):
    import numpy as np
    import torch
    files = [root / "test" / row["path"] for row in rows]
    motion = ev.MotionLib([str(f) for f in files], kin, dev, robot.load_motion)
    assert motion.clip_len.tolist() == [r["frames"] for r in rows]
    poses = []
    for file, row in zip(files, rows):
        with np.load(file, allow_pickle=False) as z:
            x = z["kpt2gv_pose"]
            assert x.shape == (row["frames"], 14, 4, 4) and np.isfinite(x).all()
            assert np.all(x[..., 3, :] == np.array([0, 0, 0, 1]))
            poses.append(torch.from_numpy(x))
    motion.kpt = torch.cat(poses).to(dev)
    # 不同类别允许同名文件，统计统一用相对路径。
    motion.names = [r["path"] for r in rows]
    return motion


def stored_score(sc):
    # 与原 HumanTracker 零样本评测相同，三处评分读数和 CPU 复核都以 NPZ 为准。
    # 单独的命名空间，保持控制器的目标和原 LAFAN1 评分器不变。
    code = "\n".join(inspect.getsource(fn) for fn in (sc.errors, sc.score, sc.add_reasons))
    for frame, n in (("frames", 2), ("starts[w] + f", 1)):
        src = f"navigation(motion.body_p[{frame}].double(), motion.body_R[{frame}].double())"
        assert code.count(src) == n
        code = code.replace(src, f"(motion.kpt[{frame}, :, :3, 3].double(), motion.kpt[{frame}, :, :3, :3].double())")
    assert code.count("tolerance = 2e-5") == 1
    ns = dict(vars(sc))
    exec(compile(code.replace("tolerance = 2e-5", "tolerance = 1e-4"), "<HumanTracker NPZ>", "exec"), ns)
    return ns["score"], ns["add_reasons"]


def metrics(clips):
    n = len(clips)
    passed = sum(int(r["success_rate"]) for r in clips)
    return dict(total=n, strict_pass=passed, success_rate=passed/n,
                completion=sum(r["completion"] for r in clips)/n,
                official_rate=sum(r["official_success"] for r in clips)/n)


def run(args, bundle, index, evaluate, sha, save, ev):
    import torch
    data = check_index(args.humantracker, index, sha)
    meta = bundle[-1]
    assert sha(ev.get_robot("g1").mjcf_path) == data["mjcf_sha256"]
    assert meta["upstream_sha256"] == data["upstream_sha256"]
    ident = dict(index=sha(index), batch=args.batch, weights=meta["weights_sha256"], method=args.method,
                 controller=meta["controller_sha256"], evaluator=meta["evaluation_sha256"],
                 heldout=sha(__file__), scorer=meta["scorer_sha256"], graph=not args.no_graph)
    rows = data["clips"]
    clips = {}
    assert args.batch > 0
    for i in range(0, len(rows), args.batch):
        sub = rows[i:i+args.batch]
        dst = args.output.parent / "batches" / args.method / f"{i:04}.json"
        if dst.exists():
            res = json.loads(dst.read_text(encoding="utf8"))
            assert res["identity"] == ident, f"请换输出目录，批次配置不同 {dst}"
        else:
            res = evaluate(args, bundle, sub)
            save(dst, dict(**res, identity=ident))
            gc.collect()
            torch.cuda.empty_cache()
        assert set(res["per_clip"]) == {r["path"] for r in sub}
        clips.update(res["per_clip"])
        print(f"HumanTracker {len(clips)}/{len(rows)}", flush=True)
    groups = defaultdict(list)
    for r in clips.values():
        groups[r["category"]].append(r)
    return dict(**meta, **metrics(clips.values()), reps=1, clips=len(clips), per_clip=clips,
                test_source=data["source"], test_index_sha256=ident["index"], identity=ident,
                categories={k: metrics(v) for k, v in groups.items()})

