"""No simulation. Check exact data, stage boundary seals and generated files."""
import csv
import json
from pathlib import Path
import sys

from prepare53 import ROOT, COUNTS, PINS, CATEGORIES, T3_SHA, sha


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def folder(t):
    return ROOT / "jacobian" / f"T{t}"


def clips(t):
    with (ROOT / "manifest.csv").open(encoding="utf-8-sig") as f:
        return {r["clip"]: r["sha256"] for r in csv.DictReader(f)
                if r["task"] == f"T{t}"}


def check_seal(t):
    if not __debug__:
        raise RuntimeError("CL53 requires Python assertions")
    assert t in range(3, 8)
    p = ROOT / "state" / f"T{t}.json"
    path = ROOT / "state" / f"T{t}" / "last.pt"
    assert p.is_file() and not p.is_symlink() and path.is_file() and not path.is_symlink()
    assert p.resolve().is_relative_to(ROOT) and path.resolve().is_relative_to(ROOT)
    d = read(p)
    assert d["t"] == t and d["protocol"] == sha(ROOT / "protocol.json")
    assert d["checkpoint_sha256"] == sha(folder(t) / "last.pt")
    assert d["model_sha"] == sha(path)
    print(f"Checked seal T{t} {sha(p)}")
    return sha(p)


def check_stage(t):
    assert t in range(3, 8)
    d = folder(t)
    score = read(d / "current.json")
    assert score["iteration"] == 500*t and score["reps"] == 4 and score["cuda_graph"]
    assert score["weights_sha256"] == sha(d / "last.pt")
    assert score["scorer_sha256"] == PINS["cl33/score.py"]
    if t == 3:
        assert score["weights_sha256"] == T3_SHA
        assert score["manifest_sha256"] == PINS["cl38/manifest.csv"]
        assert score["wrapper_sha256"] == PINS["cl38/score38.py"]
    else:
        assert score["manifest_sha256"] == sha(ROOT / "manifest.csv")
        assert score["wrapper_sha256"] == sha(ROOT / "score53.py")
    expected = clips(t)
    assert set(score["per_clip"]) == set(expected)
    assert score["clips"] == len(expected) == COUNTS[t-1]
    assert score["total"] == len(expected) * 4
    assert all(len(r["replicas"]) == 4 for r in score["per_clip"].values())
    rows = [r for clip in score["per_clip"].values() for r in clip["replicas"]]
    assert score["strict_pass"] == sum(r["success"] for r in rows)
    assert score["native_pass"] == sum(r["native_pass_same_rollout"] for r in rows)
    assert abs(score["completion"]-sum(r["completion"] for r in rows)/len(rows)) < 1e-10
    assert score["nonfinite"] == sum(r["nonfinite"] for r in rows)
    mm = score["memory"]
    for key in ("moments", "joint", "recover", "control"):
        p = d / "mem" / key
        assert mm[key] == read(p.with_suffix(".json"))
        assert mm[key]["stage"] == t and mm[key]["sha256"] == sha(p.with_suffix(".npz"))
    assert mm["moments"]["clips"] == mm["joint"]["clips"] == sum(COUNTS[:t])
    assert mm["joint"]["moments_sha256"] == mm["moments"]["sha256"]
    assert mm["recover"]["basis_sha256"] == mm["joint"]["sha256"]
    assert mm["recover"]["start_sha256"] == score["weights_sha256"]
    if t >= 4:
        assert mm["recover"]["source_sha256"] == sha(ROOT / "memory53.py")
        assert sorted(p.name for p in d.glob("*.pt")) == ["last.pt"]
        assert (d / "gpu").read_text().strip() == "1"
        args = read(d / "args.json")
        prev = folder(t-1)
        assert args["iterations"] == t*500 and args["seed"] == 0
        assert args["ckpt_minutes"] == args["ckpt_every"] == 0
        assert Path(args["resume"]).resolve() == (prev / "last.pt").resolve()
        assert Path(args["motion_dir"]).resolve() == (ROOT / f"tasks/T{t}").resolve()
        aux = read(d / "distill.json")
        assert aux["memory_sha256"] == sha(prev / "mem/joint.npz")
        assert aux["local_sha256"] == sha(prev / "mem/recover.npz")
        assert mm["moments"]["previous_sha256"] == sha(prev / "mem/moments.npz")
        recorded = dict((p, h) for h, p in
                        (line.split("  ", 1) for line in (d / "source.sha256").read_text().splitlines()))
        for p in (ROOT / "state" / f"T{t-1}.json", ROOT / "protocol.json", ROOT / "train53.sh",
                  ROOT / "state" / f"T{t-1}" / "last.pt", ROOT / "score53.py", ROOT / "memory53.py",
                  ROOT / "manifest.csv", prev / "last.pt", ROOT / "prepare53.py", ROOT / "verify53.py"):
            assert recorded[str(p)] == sha(p), f"Changed since T{t} training: {p}"
        for key in ("aux", "train_log"):
            with (d / (key + ".csv")).open() as f:
                log = list(csv.DictReader(f))
            assert [int(r["iteration"]) for r in log] == list(range(t*500-450, t*500+1, 50))
            if key == "train_log":
                assert all(int(r["nonfinite"]) == 0 for r in log)
    print(f"Checked T{t}", CATEGORIES[t-1], score["strict_pass"], "/", score["total"],
          "completion", score["completion"])


def preflight(t):
    assert t in range(4, 8)
    check_seal(t-1)
    check_stage(t-1)
    # Prior stages contribute only weights, statistics, seal and logs. Only
    # the current stage's motion files are hashed or loaded for a new update.
    actual = {p.stem: sha(p) for p in (ROOT / f"tasks/T{t}").glob("*.csv")}
    assert len(actual) == COUNTS[t-1] and actual == clips(t)
    if (ROOT / "state" / f"T{t}.json").exists():
        check_stage(t)
        check_seal(t)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("CL53 requires Python assertions")
    fn = {"preflight": preflight, "current": check_stage, "seal": check_seal}[sys.argv[1]]
    fn(int(sys.argv[2]))
