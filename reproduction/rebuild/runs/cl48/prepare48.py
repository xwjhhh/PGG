"""Prepare CL48 under runs/cl48 using the pinned CL38 Jacobian recipe."""
from pathlib import Path
import csv
import hashlib
import io
import json

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
C = BASE / 'cl38'
ORDER = (1, 2, 3, 4, 5, 7, 6)
CATEGORIES = ('walk', 'run', 'sprint', 'jump', 'dance', 'fall', 'fight')
COUNTS = (12, 4, 2, 3, 8, 6, 5)
SOURCE = 'jacobian_src/src/blinkmimic/'
PINS = {
    'cl38/' + SOURCE + 'train.py': '6c2d895675f6155d0f1f3d8f0d46c39291bb2aef6f398f4f8befa28e37e0bb75',
    'cl38/' + SOURCE + 'protect34.py': '0e906e3df8fe34ddb16f34a890809a1d77f500b1734cbea68a7d7a9da50a4a37',
    'cl38/memory38.py': '1b285474efacf806fd25e6b9c6b86c50e17aacee3f060e774eedc97056548073',
    'cl38/score38.py': '5231e1c0b2659e0c644a8f15772b15373a62404365dd3a868d31e7e6d9e57762',
    'cl38/env.sh': '571a887328de91005da9da76bd4b259e63a416f834604033839f9055f32ba1d0',
    'cl38/manifest.csv': '677bb4d5ec45cd073e49526a7ca0703a61ed06f99f3d2adff2ada336aefe4c7d',
    'cl33/presets.sh': '6721a46d70be9ecf6e5d0ee96f435708dfbe4fc01d28668af1561de26acddea2',
    'cl33/score.py': 'a5b0086c3a033ad508887eafbb906d545d521a72e95975d271e5f221af36bcbe',
}
T5_SHA = '10f1c7b57038fe33d6f02c59781a064166134fdbc98bbd20e68b296f0a61f9bd'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
        raise ValueError(f'Outside CL48 output directory: {path}')
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f'Existing file differs: {path}')
    else:
        with path.open('xb') as fp:
            fp.write(data)


def link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.parent.resolve().is_relative_to(ROOT) or not target.is_dir():
        raise ValueError((path, target))
    if not path.is_symlink():
        path.symlink_to(target.resolve(), target_is_directory=True)
    if path.resolve() != target.resolve():
        raise ValueError(f'Wrong symlink: {path}')


def rewrite(src, dest, changes):
    s = src.read_text(encoding='utf-8')
    for before, after in changes:
        if s.count(before) != 1:
            raise ValueError((src, before))
        s = s.replace(before, after)
    compile(s, str(dest), 'exec')
    output(dest, s.encode('utf-8'))


def generate():
    for rel, expected in PINS.items():
        if sha(BASE / rel) != expected:
            raise ValueError(f'CL38 source changed: {rel}')
    old = list(csv.DictReader((C / 'manifest.csv').read_text(encoding='utf-8-sig').splitlines()))
    rows = []
    for t, original in enumerate(ORDER, 1):
        group = [dict(r, task=f'T{t}') for r in old if r['task'] == f'T{original}']
        assert len(group) == COUNTS[t-1] and {r['category'] for r in group} == {CATEGORIES[t-1]}
        rows.extend(group)
    assert len(rows) == len({r['clip'] for r in rows}) == len(old) == 40
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    output(ROOT / 'manifest.csv', buf.getvalue().encode('utf-8'))
    output(ROOT / 'all_dir', (C / 'all_dir').read_bytes())
    for f in sorted((C / SOURCE).rglob('*.py')):
        dst = ROOT / f.relative_to(C)
        if f.name == 'protect34.py':
            rewrite(f, dst, [('(12,4,2,3,8,5,6)[start//500]', '(12,4,2,3,8,6,5)[start//500]')])
        else:
            output(dst, f.read_bytes())
    counts = ('(12, 4, 2, 3, 8, 5, 6)', str(COUNTS))
    rewrite(C / 'memory38.py', ROOT / 'memory48.py', [
        counts, ("'dance', 'fight', 'fallAndGetUp'", "'dance', 'fallAndGetUp', 'fight'")])
    rewrite(C / 'score38.py', ROOT / 'score48.py', [
        counts,
        ('import memory38', 'import memory48 as memory38'),
        ('assert train == current or (stage == 7 and train == full), (stage, train)',
         'assert train == current, (stage, train)'),
        ('    assert target == train or (stage == 7 and target == full), (target, train)',
         '''    assert target == train or (stage == 7 and target == full), (target, train)
    if target == full:
        assert args.mem_out is None and args.mem_in is None
        assert (ROOT / "frozen_selection.json").is_file(), "Freeze CL47 decision before full evaluation"''')])
    output(ROOT / 'order.json', (json.dumps(dict(categories=CATEGORIES, cl38_task_ids=ORDER,
           counts=COUNTS, reused_stages=[1, 2, 3, 4, 5], seed=0, stage_steps=500,
           previous_checkpoint_sha256=T5_SHA, sources=PINS), indent=2) + '\n').encode())


def prepare():
    if not __debug__:
        raise RuntimeError('CL48 requires Python assertions')
    generate()
    link(ROOT / 'jacobian_src/data', C / 'jacobian_src/data')
    for i, original in enumerate(ORDER, 1):
        link(ROOT / f'tasks/T{i}', C / f'tasks/T{original}')
        if i <= 5:
            prefix = 'common' if i == 1 else 'jacobian'
            link(ROOT / prefix / f'T{i}', C / prefix / f'T{i}')
    for i in (6, 7):
        stage = ROOT / f'jacobian/T{i}'
        if stage.is_symlink() or not stage.resolve().is_relative_to(ROOT):
            raise ValueError(stage)
    if sha(ROOT / 'jacobian/T5/last.pt') != T5_SHA:
        raise ValueError('Unexpected T5 checkpoint')
    print('Prepared CL48', CATEGORIES, COUNTS)


if __name__ == '__main__':
    prepare()
