"""A frozen B2 teacher and a reference-context weighted action loss."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import torch
from .local import context, features, keys, stats


@torch.no_grad()
def prepare(motion, old_stats_path: str, log_dir: str, mode: str, coefficient: float):
    device = motion.device
    old = torch.as_tensor(np.load(old_stats_path), device=device, dtype=torch.float64)
    new = stats(motion)
    system = old + new
    system.diagonal().add_(2e-4)
    w = torch.linalg.solve(system, (new - old)[:, -1]).float()
    augmented = w.double()
    mean_old = float((old[:, -1] @ augmented).item())
    mean_new = float((new[:, -1] @ augmented).item())
    var_old = max(0., float((augmented @ old @ augmented).item()) - mean_old**2)
    var_new = max(0., float((augmented @ new @ augmented).item()) - mean_new**2)
    threshold = 0.5 * (mean_old + mean_new)
    temperature = max(0.15, 0.5 * (0.5 * (var_old + var_new))**0.5)
    key, offset = keys(device)
    scores = []
    frames = torch.arange(motion.num_frames, device=device)
    for ix in frames.split(4096):
        x = features(context(motion.goal(ix, 10)), key, offset)
        scores.append(x @ w[:-1] + w[-1])
    score = torch.cat(scores)
    weights = torch.sigmoid(((threshold - score) / temperature).clamp(-12., 12.)).clamp(.05, .95)
    motion.distill_weight = weights
    meta = dict(mode=mode, coefficient=coefficient, sample_every="real_history_start",
                old_stats_sha256=hashlib.sha256(Path(old_stats_path).read_bytes()).hexdigest(),
                old_score_mean=mean_old, new_score_mean=mean_new,
                old_score_std=var_old**.5, new_score_std=var_new**.5,
                score_threshold=threshold, score_temperature=temperature,
                t3_old_weight_mean=weights.mean().item(),
                t3_old_weight_q10=torch.quantile(weights, .1).item(),
                t3_old_weight_q50=torch.quantile(weights, .5).item(),
                t3_old_weight_q90=torch.quantile(weights, .9).item(),
                frames=motion.num_frames, clips=len(motion.names))
    Path(log_dir, "distill.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("CL28 router calibration", json.dumps(meta, sort_keys=True), flush=True)
    del old, new, system
    return weights
