"""Check checkpoint handoffs, reference sets and CL48 result integrity."""
import csv
import json
from pathlib import Path
import sys
from prepare48 import ROOT, COUNTS, PINS, CATEGORIES, output, sha


def read(p):
    return json.loads(p.read_text())


def folder(t):
    return ROOT / 'jacobian' / f'T{t}'


def clips(t):
    with (ROOT / 'manifest.csv').open() as stream:
        return {r['clip']: r['sha256'] for r in csv.DictReader(stream)
                if t is None or r['task'] == f'T{t}'}


def check_stage(t, full=False):
    assert t in (5, 6, 7) and (not full or t == 7)
    d = folder(t)
    data = read(d / ('all.json' if full else 'current.json'))
    assert data['iteration'] == 500*t and data['reps'] == 4 and data['cuda_graph']
    assert data['weights_sha256'] == sha(d / 'last.pt')
    assert data['scorer_sha256'] == PINS['cl33/score.py']
    if t >= 6:
        assert data['manifest_sha256'] == sha(ROOT / 'manifest.csv')
        assert data['wrapper_sha256'] == sha(ROOT / 'score48.py')
    expected = clips(None if full else t)
    assert set(data['per_clip']) == set(expected)
    assert data['clips'] == len(expected) and data['total'] == len(expected)*4
    rows = [r for clip in data['per_clip'].values() for r in clip['replicas']]
    assert len(rows) == data['total']
    assert data['strict_pass'] == sum(r['success'] for r in rows)
    assert data['native_pass'] == sum(r['native_pass_same_rollout'] for r in rows)
    assert abs(data['completion'] - sum(r['completion'] for r in rows)/len(rows)) < 1e-10
    if full:
        assert 'memory' not in data
        frozen = read(ROOT / 'frozen_selection.json')
        assert frozen['T7_weights_sha256'] == data['weights_sha256']
    else:
        mm = data['memory']
        for key in ('moments', 'joint', 'recover', 'control'):
            p = d / 'mem' / key
            assert mm[key] == read(p.with_suffix('.json'))
            assert mm[key]['stage'] == t and mm[key]['sha256'] == sha(p.with_suffix('.npz'))
        assert mm['moments']['clips'] == mm['joint']['clips'] == sum(COUNTS[:t])
        assert mm['joint']['moments_sha256'] == mm['moments']['sha256']
        assert mm['recover']['basis_sha256'] == mm['joint']['sha256']
        assert mm['recover']['start_sha256'] == data['weights_sha256']
        if t >= 6:
            assert mm['recover']['source_sha256'] == sha(ROOT / 'memory48.py')
            assert mm['moments']['previous_sha256'] == sha(folder(t-1)/'mem/moments.npz')
    if t >= 6:
        assert sorted(p.name for p in d.glob('*.pt')) == ['last.pt']
        args = read(d / 'args.json')
        prev = folder(t-1)
        assert args['iterations'] == t*500 and args['seed'] == 0
        assert args['ckpt_minutes'] == args['ckpt_every'] == 0
        assert Path(args['resume']).resolve() == (prev/'last.pt').resolve()
        assert Path(args['motion_dir']).resolve() == (ROOT/f'tasks/T{t}').resolve()
        aux = read(d / 'distill.json')
        assert aux['memory_sha256'] == sha(prev / 'mem/joint.npz')
        assert aux['local_sha256'] == sha(prev / 'mem/recover.npz')
        for key in ('aux', 'train_log'):
            with (d / (key + '.csv')).open() as stream:
                log = list(csv.DictReader(stream))
            assert [int(r['iteration']) for r in log] == list(range(t*500-450, t*500+1, 50))
            if key == 'train_log':
                assert all(int(r['nonfinite']) == 0 for r in log)
    print(f'Checked T{t}', 'all' if full else CATEGORIES[t-1],
          data['strict_pass'], '/', data['total'], 'completion', data['completion'])


def freeze(path):
    check_stage(7)
    decision = read(path)
    if not isinstance(decision, dict) or not decision:
        raise ValueError('Expected a nonempty selector decision object')
    frozen = dict(decision=decision, decision_sha256=sha(path),
                  manifest_sha256=sha(ROOT/'manifest.csv'),
                  T7_weights_sha256=sha(folder(7)/'last.pt'))
    if (folder(7)/'all.json').exists() and not (ROOT/'frozen_selection.json').exists():
        raise FileExistsError('An all-set score predates the selector lock')
    output(ROOT / 'frozen_selection.json', (json.dumps(frozen, indent=2, allow_nan=False)+'\n').encode())


def main():
    if not __debug__:
        raise RuntimeError('CL48 requires Python assertions')
    mode = sys.argv[1]
    if mode == 'freeze':
        freeze(Path(sys.argv[2]))
    elif mode == 'full':
        check_stage(7, True)
    elif mode == 'current':
        check_stage(int(sys.argv[2]))
    elif mode == 'preflight':
        t = int(sys.argv[2])
        assert t in (6, 7)
        check_stage(t-1)
        # Hash current references only. Previous inputs are checkpoint and memory.
        actual = {p.stem: sha(p) for p in (ROOT / f'tasks/T{t}').glob('*.csv')}
        assert len(actual) == COUNTS[t-1] and actual == clips(t)
    else:
        raise ValueError(mode)


if __name__ == '__main__':
    main()
