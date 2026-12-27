"""Prepare the CL53 order on the server from frozen CL38 sources.

The generated server tree is runs/cl53. T1-T3 reuse CL38 checkpoints, while
T4-T7 train one 500-iteration stage at a time in a new order.
"""
from pathlib import Path
import csv
import hashlib
import io
import json

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
C = BASE / "cl38"
ORDER = (1, 2, 3, 6, 4, 7, 5)
CATEGORIES = ("walk", "run", "sprint", "fight", "jump", "fall", "dance")
COUNTS = (12, 4, 2, 5, 3, 6, 8)
SOURCE = "jacobian_src/src/blinkmimic/"
PINS = {
    "cl38/" + SOURCE + "train.py": "6c2d895675f6155d0f1f3d8f0d46c39291bb2aef6f398f4f8befa28e37e0bb75",
    "cl38/" + SOURCE + "protect34.py": "0e906e3df8fe34ddb16f34a890809a1d77f500b1734cbea68a7d7a9da50a4a37",
    "cl38/memory38.py": "1b285474efacf806fd25e6b9c6b86c50e17aacee3f060e774eedc97056548073",
    "cl38/score38.py": "5231e1c0b2659e0c644a8f15772b15373a62404365dd3a868d31e7e6d9e57762",
    "cl38/env.sh": "571a887328de91005da9da76bd4b259e63a416f834604033839f9055f32ba1d0",
    "cl38/manifest.csv": "677bb4d5ec45cd073e49526a7ca0703a61ed06f99f3d2adff2ada336aefe4c7d",
    "cl33/presets.sh": "6721a46d70be9ecf6e5d0ee96f435708dfbe4fc01d28668af1561de26acddea2",
    "cl33/score.py": "a5b0086c3a033ad508887eafbb906d545d521a72e95975d271e5f221af36bcbe",
}
T3_SHA = "0a3851e637b289a95738baa258dcc0423743e3f5781aacecce47c148bf66ee88"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Unsafe CL53 output: {path}")
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Existing output differs: {path}")
        return
    with path.open("xb") as f:
        f.write(data)


def link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.parent.resolve().is_relative_to(ROOT) or not target.is_dir():
        raise ValueError((path, target))
    if path.is_symlink():
        if path.resolve() != target.resolve():
            raise ValueError(f"Wrong existing link: {path}")
    elif path.exists():
        if path.resolve() != target.resolve():
            raise FileExistsError(path)
    else:
        path.symlink_to(target.resolve(), target_is_directory=True)


def replace_once(text, before, after, label):
    if text.count(before) != 1:
        raise ValueError(f"Expected one {label} occurrence, found {text.count(before)}")
    return text.replace(before, after)


def generated_source(src, rel, substitutions=()):
    text = src.read_text(encoding="utf-8")
    for before, after, label in substitutions:
        text = replace_once(text, before, after, label)
    compile(text, str(ROOT / rel), "exec")
    output(ROOT / rel, text.encode("utf-8"))
    return sha(src), sha(ROOT / rel)


def generate():
    for rel, expected in PINS.items():
        if sha(BASE / rel) != expected:
            raise ValueError(f"Pinned source changed: {rel}")
    if sha(C / "jacobian/T3/last.pt") != T3_SHA:
        raise ValueError("CL38 T3 checkpoint differs from the CL53 starting point")

    old = list(csv.DictReader((C / "manifest.csv").read_text(encoding="utf-8-sig").splitlines()))
    rows = []
    for stage, source_stage in enumerate(ORDER, 1):
        group = [dict(r, task=f"T{stage}") for r in old if r["task"] == f"T{source_stage}"]
        if len(group) != COUNTS[stage - 1] or {r["category"] for r in group} != {CATEGORIES[stage - 1]}:
            raise ValueError((stage, source_stage, len(group), {r["category"] for r in group}))
        rows.extend(group)
    if len(rows) != len({r["clip"] for r in rows}) or len(rows) != 40:
        raise ValueError("Expected forty unique clips")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    output(ROOT / "manifest.csv", buf.getvalue().encode("utf-8"))
    output(ROOT / "all_dir", (C / "all_dir").read_bytes())

    srcroot = C / "jacobian_src"
    for src in sorted((C / SOURCE).rglob("*.py")):
        rel = src.relative_to(srcroot)
        substitutions = ()
        if rel.as_posix() == "src/blinkmimic/protect34.py":
            substitutions = (("(12,4,2,3,8,5,6)[start//500]",
                              "(12,4,2,5,3,6,8)[start//500]", "protection task counts"),)
        generated_source(src, Path("jacobian_src") / rel, substitutions)

    _, memory_sha = generated_source(
        C / "memory38.py", Path("memory53.py"),
        (("(12, 4, 2, 3, 8, 5, 6)", str(COUNTS), "memory stage counts"),
         ("'jumps', 'dance', 'fight', 'fallAndGetUp'", "'fight', 'jumps', 'fallAndGetUp', 'dance'",
          "memory category order")))
    _, score_sha = generated_source(
        C / "score38.py", Path("score53.py"),
        (("(12, 4, 2, 3, 8, 5, 6)", str(COUNTS), "scorer stage counts"),
         ("import memory38", "import memory53 as memory38", "scorer memory module"),
         ("assert train == current or (stage == 7 and train == full), (stage, train)",
          "assert train == current, (stage, train)", "current training dataset"),
         ("    assert target == train or (stage == 7 and target == full), (target, train)",
          """    assert target == train or (stage == 7 and target == full), (target, train)
    if target == full:
        assert args.mem_out is None and args.mem_in is None
        from verify53 import check_seal
        check_seal(7)
        assert args.run_dir.resolve() == (ROOT / 'jacobian/T7').resolve()""", "T7 selector lock")))
    source_pins = dict(PINS)
    source_pins["cl53/" + SOURCE + "protect34.py"] = sha(ROOT / SOURCE / "protect34.py")
    order = dict(categories=CATEGORIES, cl38_task_ids=ORDER, counts=COUNTS,
                 reused_stages=[1, 2, 3], seed=0, stage_steps=500,
                 previous_checkpoint_sha256=T3_SHA, memory53_sha256=memory_sha,
                 score53_sha256=score_sha, sources=source_pins)
    output(ROOT / "order.json", (json.dumps(order, indent=2) + "\n").encode())


def prepare():
    if not __debug__:
        raise RuntimeError("CL53 requires Python assertions")
    generate()
    link(ROOT / "jacobian_src/data", C / "jacobian_src/data")
    for stage, source_stage in enumerate(ORDER, 1):
        link(ROOT / f"tasks/T{stage}", C / f"tasks/T{source_stage}")
        if stage <= 3:
            bank = "common" if stage == 1 else "jacobian"
            link(ROOT / f"{bank}/T{stage}", C / f"{bank}/T{source_stage}")
    if sha(ROOT / "jacobian/T3/last.pt") != T3_SHA:
        raise ValueError("CL53 T3 must equal the common CL38 Jacobian checkpoint")
    for stage in range(4, 8):
        path = ROOT / f"jacobian/T{stage}"
        if path.is_symlink() or path.exists() and not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Trained CL53 stage is not isolated: {path}")
    (ROOT / "state").mkdir(exist_ok=True)
    print("Prepared CL53", CATEGORIES, COUNTS, "waiting for externally sealed decisions")


if __name__ == "__main__":
    prepare()
