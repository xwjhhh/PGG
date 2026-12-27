"""CL38 online task-boundary memory, compatible with CL34/36 statistics.

Read only that stage's motions and policy rollout, plus *aggregate* moments
from the previous boundary. Persist no observations, actions or trajectories.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import time

import numpy as np
from scipy.signal import find_peaks
import torch

D, K, STRIDE = 1720, 256, 5
LOCAL_CAP = 7
OFFSETS = np.arange(-12, 1, 2)
REPS = 4


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _store(root, key, info, **arrays):
    dest = root / (key + '.npz')
    tmp = root / (key + '.tmp.npz')
    np.savez(tmp, **arrays)
    tmp.replace(dest)
    metadata = dict(info, bytes=dest.stat().st_size, sha256=sha(dest),
                    shapes={k: list(v.shape) for k, v in arrays.items()},
                    payload=sum(a.nbytes for a in arrays.values()))
    temp = dest.with_suffix('.json.tmp')
    temp.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    temp.replace(dest.with_suffix('.json'))
    return metadata


def _history(m, pi):
    from blinkmimic.rotations import mat_to_6d
    device = m.q.device
    rel = mat_to_6d(torch.eye(3, device=device))
    offsets = torch.arange(-9, 1, device=device)

    def make(frames):
        f = torch.as_tensor(frames, device=device, dtype=torch.long)
        ids = m.clip_id[f]
        past = torch.maximum(f[:, None] + offsets, m.clip_start[ids, None])
        assert (m.clip_id[past] == ids[:, None]).all()
        assert (m.clip_id[m.future_frames(f, 10)] == ids[:, None]).all()
        q = m.q[past] - pi.ref_q0
        obs = torch.cat((q, m.qd[past], m.root_w_local[past], -m.root_R[past, 2, :],
                         q / pi.ref_alpha, rel.expand(*q.shape[:2], -1)), -1)
        x = torch.cat((obs.flatten(1), m.goal(f, 10)), dim=1).cpu().double()
        assert x.shape == (len(f), D) and torch.isfinite(x).all()
        return x
    return make


def _moments(make, starts, lengths, stage, out, previous):
    """Equal weight per class, full second moment packed in float64 for streaming."""
    frames = np.concatenate([np.arange(start, start+n, STRIDE) for start, n in zip(starts, lengths)])
    mean = torch.zeros(D, dtype=torch.float64)
    second = torch.zeros(D, D, dtype=torch.float64)
    for i in range(0, len(frames), 4096):
        x = make(frames[i:i+4096])
        mean.add_(x.sum(0))
        second.addmm_(x.T, x)
    mean.div_(len(frames))
    second.div_(len(frames))
    row, col = torch.tril_indices(D, D)
    info = dict(stage=stage, clips=len(lengths), total_frames=sum(lengths), sampled_frames=len(frames),
                stride_per_clip=STRIDE, previous_sha256=None, aggregation="Equal task weight for E[x] and E[xx^T].")
    if stage > 1:
        p = Path(previous) / 'moments.npz'
        meta = json.loads(p.with_suffix('.json').read_text())
        assert meta['stage'] == stage - 1 and meta['sha256'] == sha(p)
        with np.load(p, allow_pickle=False) as z:
            prior_mean = torch.from_numpy(z['mean'])
            prior_lower = torch.from_numpy(z['lower'])
        assert prior_mean.shape == mean.shape and prior_lower.shape == row.shape
        assert prior_mean.dtype == prior_lower.dtype == torch.float64
        old = torch.empty_like(second)
        old[row, col] = old[col, row] = prior_lower
        mean.add_(prior_mean, alpha=stage-1).div_(stage)
        second.add_(old, alpha=stage-1).div_(stage)
        for k in ('clips', 'total_frames', 'sampled_frames'):
            info[k] += meta[k]
        info['previous_sha256'] = meta['sha256']
    else:
        assert previous is None
    assert torch.isfinite(mean).all() and torch.isfinite(second).all()
    summary = _store(out, 'moments', info, mean=mean.numpy(), lower=second[row, col].numpy())
    return mean, second, summary


def _pca(mean, second, summary, out):
    cov = second - torch.outer(mean, mean)
    cov = .5 * (cov + cov.T)
    scale = cov.diagonal().clamp_min(0).sqrt().clamp_min(.01)
    cor = cov / scale[None, :] / scale[:, None]
    eig, vec = torch.linalg.eigh(cor)
    assert eig[-K] > 0 and eig.min() > -1e-7
    lam = eig[-K:].flip(0)
    basis = vec[:, -K:].T.flip(0)
    factor = (lam.sqrt()[:, None] * basis * scale[None, :]).float().contiguous()
    assert factor.shape == (K, D) and torch.isfinite(factor).all()
    restored = factor.double().T @ factor.double()
    info = {k: summary[k] for k in ('stage', 'clips', 'total_frames', 'sampled_frames', 'stride_per_clip', 'aggregation')}
    info.update(method='joint', rank=K, moments_sha256=summary['sha256'],
                proxy='10x99 ideal history with ideal prior action and identity relative rotation, plus 10x73 reference goal',
                standardized_variance_fraction=float(lam.sum()/cor.trace()),
                raw_variance_fraction=float(restored.trace()/cov.trace()))
    assert 0 < info['raw_variance_fraction'] <= 1.000001
    mu = mean.float().contiguous()
    meta = _store(out, 'joint', info, mu=mu.numpy(), factor=factor.numpy())
    return mu.double(), factor.double(), meta


def _risk(sc, states, refs, m, kin):
    # CL36 risk. Reuse the current rollout only. Restore geometry precision before returning.
    saved = {name: getattr(kin, name) for name in ('axes', 'off_p', 'off_R')}
    try:
        for name, t in saved.items():
            setattr(kin, name, t.double())
        starts = m.clip_start[refs]
        lengths = m.clip_len[refs]
        h0, R0 = sc.errors(m, kin, states[0], starts)
        inv_R0 = torch.linalg.inv(R0)
        inv_h0 = -(inv_R0 @ h0.unsqueeze(-1))
        mask = torch.arange(len(states), device=refs.device)[:, None] < lengths
        t, world = torch.where(mask)
        indices = sc.ht.WHOLE_BODY_HEIGHT_INDICES.tolist()
        risk = torch.full(states.shape[:2], torch.inf, dtype=torch.float64, device=refs.device)
        for ts, ws in zip(t.split(32768), world.split(32768)):
            batch = states[ts, ws]
            P, R = sc.errors(m, kin, batch, starts[ws]+ts)
            dz = (P[:, :, 2] + (R[:, :, 2:3] @ inv_h0[ws]).flatten(1))[:, indices]
            pelvis = R[:, 0] @ inv_R0[ws, 0]
            angle = torch.acos(((pelvis.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1))
            ratio = torch.maximum(dz.abs().amax(-1)/.25, angle)
            risk[ts, ws] = torch.where(torch.isfinite(batch).all(1) & torch.isfinite(ratio), ratio, torch.inf)
        return risk.cpu().numpy()
    finally:
        for name, t in saved.items():
            setattr(kin, name, t)


def _select(z, names, starts, lengths):
    """Pair each recovery with one random legal offset from the same clip."""
    gen = np.random.default_rng(3601)
    for threshold in (.70, .65, .60, .55, .50, .45):
        rows, events, uniform = [], [], []
        for j, (name, start, n) in enumerate(zip(names, starts, lengths)):
            original = z[:n, j::len(names)]
            assert original.shape == (n, REPS)
            anybad = np.flatnonzero(np.max(original, axis=1) > 1.)
            stop = int(anybad[0]) if len(anybad) else n
            risk = np.median(original[:stop], axis=1)
            peaks = find_peaks(risk, height=threshold, distance=32)[0]
            peaks = [k for k in peaks if k >= 22 and k+32 < stop and k+10 < n]
            accepted = []
            for k in peaks:
                run_max = np.lib.stride_tricks.sliding_window_view(risk[k+1:k+33], 5).max(-1)
                if run_max.min() <= min(.50, threshold-.10):
                    accepted.append(k)
            cnt = len(accepted)
            controls = gen.choice(np.arange(22, stop-32), cnt, replace=False).tolist() if cnt else []
            events.extend(start+v for v in accepted)
            uniform.extend(start+v for v in controls)
            rows.append(dict(clip=name, frames=n, valid_prefix=stop, candidates=len(peaks), selected=cnt,
                             avg_peak=round(float(np.mean(risk[accepted])), 6) if cnt else '',
                             control_mean=round(float(np.mean(risk[controls])), 6) if cnt else ''))
        if len(events) >= 64:
            break
    return rows, events, uniform, threshold


def _cluster(latent):
    # Balanced spherical bisection of events. At least three events per cluster.
    n = len(latent) // 7
    assert latent.shape == (n * 7, K)
    if n < 3:
        return dict(center=np.empty((0, K), np.float32), var=np.empty((0, K), np.float32),
                    count=np.empty(0, np.int32))
    A = latent.reshape(n, 7, K)
    V = A.mean(1)
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-10)
    groups = [torch.arange(n)]
    while len(groups) < min(LOCAL_CAP, n // 3):
        candidates = [(len(g), float(V[g].var(0).sum()), i) for i, g in enumerate(groups) if len(g) >= 6]
        if not candidates:
            break
        g = groups.pop(max(candidates)[2])
        v = V[g] - V[g].mean(0)
        q = v[v.square().sum(-1).argmax()]
        for _ in range(10):
            q = v.T @ (v @ q)
            q = q / q.norm().clamp_min(1e-12)
        idx = g[(v @ q).argsort()]
        groups.extend([idx[:len(g)//2], idx[len(g)//2:]])
    pts = [A[g].flatten(0, 1) for g in groups]
    center = torch.stack([x.mean(0) for x in pts]).float().numpy()
    var = torch.stack([x.var(0, unbiased=False) for x in pts]).float().numpy()
    count = np.asarray([len(x) for x in pts], dtype=np.int32)
    assert count.sum() == len(latent) and min(count) >= 21
    assert np.isfinite(center).all() and np.isfinite(var).all() and (var >= 0).all()
    return dict(center=center, var=var, count=count)


def _local(make, z, names, starts, lengths, mu, factor, out, info):
    rows, events, uniform, threshold = _select(z, names, starts, lengths)
    with (out / 'counts.csv.tmp').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / 'counts.csv.tmp').replace(out / 'counts.csv')
    info.update(threshold=threshold, recovery_ceiling=min(.50, threshold-.10), peak_distance=32, sustain=5,
                horizon=32, offsets=OFFSETS.tolist(), control_seed=3601, reps=REPS, events=len(events),
                validity='Current class only, before first failure of any of 4 replicas.',
                fallback='global' if len(events) < 3 else None)
    if len(events) >= 3:
        scale = factor.square().sum(0).sqrt().clamp_min(.01)
        basis = factor / scale
        proj = torch.linalg.pinv(basis)
        assert torch.allclose(basis @ proj, torch.eye(K, dtype=torch.float64), atol=1e-7)
    results = {}
    for key, pks in [('control', uniform), ('recover', events)]:
        if len(pks) >= 3:
            ids = (np.array(pks)[:, None] + OFFSETS).reshape(-1)
            assert len(set(ids.tolist())) == len(ids) or key == 'control'
            points = torch.cat([((make(ids[i:i+2048])-mu)/scale) @ proj for i in range(0, len(ids), 2048)])
        else:
            points = torch.empty(0, K, dtype=torch.float64)
        arrays = _cluster(points)
        extra = dict(info, method=key, clusters=len(arrays['count']), counts=arrays['count'].tolist(),
                     windows=len(points))
        results[key] = _store(out, key, extra, **arrays)
    assert results['control']['counts'] == results['recover']['counts']
    return results


@torch.no_grad()
def collect(sc, states, refs, m, kin, pi, outdir, stage, previous=None, checkpoint=None):
    """Current task worlds in replica-major order, previous points to preceding memory dir."""
    t0 = time.monotonic()
    out = Path(outdir)
    out.mkdir(exist_ok=True, parents=True)
    stage = int(str(stage).lstrip('T'))
    assert 1 <= stage <= 7 and (previous is None or Path(previous).resolve() != out.resolve())
    assert refs.numel() % REPS == 0 and refs.numel() == states.shape[1]
    clips = refs[:len(refs)//REPS]
    assert len(clips) and len(clips.unique()) == len(clips) and torch.equal(refs, clips.repeat(REPS))
    names = [m.names[j] for j in clips.tolist()]
    expected = ('walk', 'run', 'sprint', 'dance', 'fallAndGetUp', 'fight', 'jumps')[stage-1]
    assert len(names) == (12, 4, 2, 8, 6, 5, 3)[stage-1] and all(n.startswith(expected) for n in names), names
    starts, lengths = m.clip_start[clips].tolist(), m.clip_len[clips].tolist()
    make = _history(m, pi)
    avg, second, summary = _moments(make, starts, lengths, stage, out, previous)
    mu, factor, joint = _pca(avg, second, summary, out)
    risk = _risk(sc, states, refs, m, kin)
    info = dict(stage=stage, basis_sha256=joint['sha256'], source_sha256=sha(__file__),
                start_sha256=sha(checkpoint) if checkpoint else None)
    local = _local(make, risk, names, starts, lengths, mu, factor, out, info)
    print('CL38 memory', stage, 'events', local['recover']['events'], 'clusters', local['recover']['clusters'],
          'raw PCA fraction', round(joint['raw_variance_fraction'], 5), 'seconds', round(time.monotonic()-t0, 2), flush=True)
    return dict(joint=joint, moments=summary, **local)

