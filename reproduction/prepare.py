"""Create an independent working tree for the paper. Standard library only.
python prepare.py /new/workspace {eval,build,train}
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
OLD = "<PGG_ARCHIVE_ROOT>/cl-archi/runs/"
ORDERS = (38, 48, 53, 63, 101)


def load(f):
    return json.loads(f.read_text(encoding="utf8"))


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file() or target.exists():
        raise RuntimeError(f"Unexpected path {source} -> {target}")
    shutil.copyfile(source, target)


def edit(path, old, new):
    s = path.read_bytes().decode("utf8")
    if s.count(old) != 1:
        raise RuntimeError(f"Unexpected source in {path} for {old}")
    s = s.replace(old, new)
    compile(s, str(path), "exec")
    path.write_bytes(s.encode("utf8"))


def prepare(dest, mode):
    dest = dest.resolve()
    if dest == ROOT or ROOT in dest.parents or dest.exists():
        raise SystemExit("Choose a NEW work directory outside the archive.")
    if not __debug__:
        raise SystemExit("Use normal Python with assertions enabled.")
    index = load(ROOT / "audit/server_files.json")
    dest.mkdir(parents=True, exist_ok=False)
    r = dest / "runs"
    data = dest / "data"
    for name, meta in index.items():
        # Build the work tree from ONLY the allowlisted files. All checkpoint
        # reads come from copies. No writing through hard links to the archive.
        if name.startswith("environment/"):
            continue
        if name.startswith("rebuild/"):
            if mode == "eval":
                continue
            path = name[len("rebuild/"):]
        else:
            path = name
        if path.startswith("runs/"):
            p = Path(path)
            if p.suffix == ".py" or p.name in ("manifest.csv", "protocol.json"):
                pass
            elif mode == "eval" and p.name == "last.pt":
                pass
            elif mode == "build" and path.split("/")[1] in {f"cl{x}" for x in ORDERS} and (
                p.name in ("last.pt", "train_log.csv") or "/mem/" in path or "/state/memory/" in path
            ):
                pass
            else:
                continue
        f = ROOT / name
        target = dest / path
        if ROOT not in f.resolve().parents or dest not in target.resolve().parents:
            raise RuntimeError(name)
        if digest(f) != meta.get("bundle_sha256", meta["sha256"]):
            raise RuntimeError(f"SHA-256 mismatch {name}")
        copy(f, target)
    for n in ORDERS:
        b = r / f"cl{n}"
        (b / "all_dir").write_text(str(data / "lafan1_g1") + "\n", encoding="utf8")
        with (b / "manifest.csv").open(encoding="utf8") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == 40 and {x["task"] for x in rows} == {f"T{k}" for k in range(1, 8)}
        for row in rows:
            name = row["clip"] + ".csv"
            f = data / "lafan1_g1" / name
            assert digest(f) == row["sha256"] and Path(name).name == name
            copy(f, b / "tasks" / row["task"] / name)
    # Resolve external locations only in the working copies. Never edit checkpoint bytes.
    edit(r / "cl33/score.py",
         'Path("<PGG_ARCHIVE_ROOT>/blinkmimic-main/logs/humantracker/four_pilot_s0_parll39z/upstream")',
         'Path(__file__).resolve().parents[2] / "upstream"')
    for f in r.glob("cl*/*/src/blinkmimic/g1/g1_constants.py"):
        edit(f, 'DATA_DIR = os.path.join(REPO, "data")',
             'DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(REPO))), "data")')
    replacements = [
        ("cl38/score38.py", "Path(train_folder)", "ROOT.parent"),
        ("cl110/score110.py", "Path(train_folder)", "R"),
        ("cl114/score114.py", "Path(train_folder)", "R"),
    ]
    if mode != "eval":
        replacements.extend([
            ("cl76/build76.py", "Path(base['args']['resume'])", "R"),
            ("cl110/build110.py", "Path(base['args']['resume'])", "R"),
        ])
    for script, expr, root in replacements:
        edit(r / script, expr, f"Path(str({expr}).replace({OLD!r},str({root})+'/',1))")
    if mode != "eval":
        # The server used shared directories for identical training prefixes.
        # Local copies can have different names. Respect the exact allowlisted
        # mapping and require file equality before accepting a shared path.
        edit(r / "cl110/build110.py", "def st(src,t):", """def check_resume(path, expected):
    path, expected = path.resolve(), expected.resolve()
    if path == expected:
        return True
    root = R.parent
    aliases = json.loads((root / 'shared_stages.json').read_text(encoding='utf8'))
    stage = expected.parent.relative_to(root).as_posix()
    if stage not in aliases or path != (root / aliases[stage] / 'last.pt').resolve():
        return False
    return b.sha(path) == b.sha(expected)

def st(src,t):""")
        lhs = f"Path(str(Path(base['args']['resume'])).replace({OLD!r},str(R)+'/',1))"
        edit(r / "cl110/build110.py", f"assert {lhs}.resolve()==ck(src,t-1).resolve()",
             f"assert check_resume({lhs},ck(src,t-1))")
        # The original scheduler generated gate1.npz before the CL110 loop.
        # For fresh training, compute it from the first task using the same function.
        edit(r / "cl110/build110.py", "    if order in (101,48):gate_update(src,1,means,covs)",
             """    if order in (53,63) and not (src/'state/memory/gate1.npz').is_file():
        s.update_gate(src/'state/memory',1,src/'tasks/T1')
    if order in (101,48):gate_update(src,1,means,covs)""")
        shared = load(ROOT / "rebuild/shared_stages.json")
        if mode == "build":
            for key, ref in shared.items():
                shutil.copytree(dest / ref, dest / key)
        (dest / "shared_stages.json").write_text(json.dumps(shared, indent=2), encoding="utf8")
        for order in (53, 63):
            (r / f"cl{order}/state/memory").mkdir(parents=True, exist_ok=True)
        if mode == "train":
            for path in index:
                if path.endswith("/args.json"):
                    if digest(ROOT / path) != index[path]["sha256"]:
                        raise RuntimeError(f"Corrupt training configuration {path}")
                    copy(ROOT / path, dest / "config" / path.removeprefix("rebuild/"))
    copy(ROOT / "run_paper.py", dest / "run_paper.py")
    (dest / "mode.txt").write_text(mode, encoding="ascii")
    print(f"Prepared {dest} ({mode}). No simulation was started.")
    print(f'cd "{dest}"')
    print("python run_paper.py --plan")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("mode", choices=("eval", "build", "train"), nargs="?", default="eval")
    opts = parser.parse_args()
    prepare(opts.dest, opts.mode)
