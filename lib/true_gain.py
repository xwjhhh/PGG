"""论文实验 04 与真实收益参照。只在统一评测器内调用。

gain_accuracy 沿 PGG-stay 的实际轨迹，从同一状态在 MuJoCo-Warp 闭环跑两条分支。
比较同一起点、同一来源的模型收益和仿真收益，报告符号准确率、平衡准确率及误调用。
true_gate 让仿真器前瞻选当前区块。它可读取未来参考，仅作特权参照。
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

H = 32
MODES = {"sign": "gain_accuracy", "oracle": "true_gate",
         "gain_accuracy": "gain_accuracy", "true_gate": "true_gate"}


def _view(env, key):
    """Access the live Warp storage, without assuming a wrapper has every field."""
    import torch
    import warp as wp
    buf = getattr(env.sim.wp_data, key, None)
    if buf is not None:
        return buf if isinstance(buf, torch.Tensor) else wp.to_torch(buf)
    wrapped = getattr(env.sim.data, key, None)
    tensor = getattr(wrapped, "_tensor", wrapped)
    if not isinstance(tensor, torch.Tensor):
        raise RuntimeError(f"缺少 MuJoCo 积分状态 {key}，不能保证配对分支起点一致。")
    return tensor


class _Replay:
    """A second simulator isolates all branches from the physical rollout.

    This implementation intentionally targets this paper's G1, implicit PD, no
    activation state, no sensor buffers, no action delay, no DR and a fixed plane.
    Snapshot both integration and solver warm-start inputs. The derived quantities
    used by the policy are computed from qpos/qvel in TrackingSim.state().
    """

    def __init__(self, env, gate, refs):
        import torch
        from blinkmimic.env import TrackingSim, make_sim

        model = env.sim.mj_model
        if (not env.eval_mode or env.randomize or env.push_enabled or env.pipe.stateful
                or env.spec.has_action_delay or env.reset_noise or env.spec.name != "g1"
                or any(getattr(model, key, 0) for key in
                       ("na", "nmocap", "nplugin", "neq", "nuserdata", "nhistory"))):
            raise RuntimeError("仅支持论文中的无随机化 G1 评测，当前模型含未覆盖的动态状态。")
        self.live, self.gate = env, gate
        self.end = env.motion.clip_end[refs]
        with torch.random.fork_rng(devices=[0]):
            self.shadow = TrackingSim(make_sim(env.spec), env.N, env.spec, env.motion,
                                      env.mdp, env.device, gamma=env.gamma,
                                      eval_mode=True, randomize=False)
        shadow = self.shadow
        if not (torch.equal(shadow.scene.env_origins, env.scene.env_origins)
                and torch.equal(shadow.xi, env.xi)
                and torch.equal(shadow.alpha, env.alpha)
                and torch.equal(shadow.default_q, env.default_q)):
            raise RuntimeError("主仿真器与分支仿真器的参数不同。")
        keys = ("time", "qpos", "qvel", "qacc_warmstart", "ctrl",
                "qfrc_applied", "xfrc_applied")
        self.buffers = {name: (_view(env, name), _view(shadow, name)) for name in keys}
        for name in ("joint_pos_target", "joint_vel_target", "joint_effort_target"):
            self.buffers[name] = (getattr(env.robot.data, name), getattr(shadow.robot.data, name))
        for name, (src, dst) in self.buffers.items():
            if src.shape != dst.shape or src.dtype != dst.dtype or src.data_ptr() == dst.data_ptr():
                raise RuntimeError(f"分支状态 {name} 未隔离。")
        self.restores = 0
        self.audit = {}

    def _restore(self):
        # The live simulator never advances between the two restores. This avoids
        # losing information by converting qpos/quaternions through an FK state.
        import torch
        e = self.shadow
        for src, dst in self.buffers.values():
            dst.copy_(src)
        for name in ("f", "ep_step", "a_prev", "xi", "start_bin", "done_eval", "failed_eval",
                     "ep_ret", "ep_disc_ret", "obs_fresh"):
            getattr(e, name).copy_(getattr(self.live, name))
        e._obs = e._obs_state = None
        if self.restores < 2:
            for key, (src, dst) in self.buffers.items():
                if not torch.equal(src, dst):
                    raise RuntimeError(f"恢复状态不一致 {key}")
            for a, b in zip(self.live.state(), e.state()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.restores += 1

    def branch(self, history, origin, patched, horizon=H):
        import torch
        self._restore()
        e = self.shadow
        h = history.clone()
        frame = e.f.clone()
        total = e.ep_ret.new_zeros(e.N)
        discount = 1.0
        for k in range(horizon):
            g = e.motion.goal(e.f, 10)
            # Match the policies in CL87.imagine_track_return, including the
            # normalization used by the trunk and the source-specific adapter.
            action = (self.gate.candidate_action(h, g, origin)
                      if patched else self.gate.pi(h, g))
            transition = e.step(action)
            valid = frame + k < self.end
            total.add_(discount * torch.where(valid, transition["terms"]["track"], 0.))
            discount *= self.gate.gamma
            e.f = torch.minimum(e.f, self.end - 1)
            if k + 1 < horizon:
                h = torch.cat((h[:, 1:], e.observe().unsqueeze(1)), 1)
        return total

    def paired(self, history, origin):
        import torch
        base = self.branch(history, origin, False)
        alt = self.branch(history, origin, True)
        if not self.audit:
            # A/A control for solver nondeterminism or incompletely restored state.
            repeat = self.branch(history, origin, False)
            drift = (repeat - base).abs()
            if not torch.isfinite(drift).all():
                raise RuntimeError("同臂重复检查出现非有限收益。")
            self.audit = {"snapshot_fields": sorted(self.buffers),
                          "first_block_aa_max_abs": float(drift.max()),
                          "first_block_aa_mean_abs": float(drift.mean()),
                          "first_block_aa_n": len(drift)}
        return base, alt


def _oracle_action(gate, h, g, shadow, decision):
    """A perfect local simulator return can still lose on full-clip success."""
    import torch
    stage, origin = gate.propose(g)
    boundary = ((gate.env.ep_step % H == 0) & (gate.env.ep_step < gate.lengths))
    delta = torch.zeros_like(origin, dtype=torch.float32)
    computed = torch.zeros_like(boundary)
    pair = None
    if decision:
        base, alt = shadow.paired(h, origin)
        delta = alt - base
        take = (origin > 0) & torch.isfinite(delta) & (delta > 0)
        gate.held.copy_(torch.where(boundary, torch.where(take, origin, 0), gate.held))
        computed = torch.ones_like(boundary)
        pair = (base, alt)
    row = torch.stack((stage.float(), origin.float(), delta, gate.held.float(),
                       boundary.float(), computed.float(), delta, origin.float()), -1)
    gate.trace.index_copy_(0, gate.step, row[None])
    gate.step.add_(1)
    return gate.candidate_action(h, g, gate.held), pair


def simulate(env, m, pi, k, hist, refs, graph, *, gate, mode, capture):
    """Drop-in score38.simulate for the two paired experiments. No outer graph."""
    import torch
    from blinkmimic.mdp import MAX_STEP_REWARD, flatten_state
    mode = MODES[mode]
    if k != 10 or hist != 10 or gate.period != H or gate.env is not env or gate.pi is not pi:
        raise ValueError("实验需要 CL87 的 10 帧预览、10 帧历史与 32 步区块。")
    if int(gate.step) != 0 or gate.origins != list(range(7)):
        raise ValueError("请从全新的 CL87 六修正控制器开始。")
    if mode == "gain_accuracy":
        import sys
        # Check the actual module backing the imported paper method, even
        # when gate is a subclass declared by the new evaluation driver.
        module = next((sys.modules[c.__module__] for c in type(gate).__mro__
                       if c.__name__ == "BenefitGate"), None)
        if (gate.wm is None or module is None or module.H != H or module.PATCH_STEPS != H):
            raise ValueError("收益符号诊断使用完整 PGG-stay 的两条 32 步分支。")
    with torch.no_grad():
        n, dev = len(refs), m.device
        steps = int(m.clip_len.max()) - 1
        if not torch.equal(refs, torch.arange(len(m.names), device=dev).repeat(n // len(m.names))):
            raise ValueError("副本排列需与严格评分器一致。")
        cap = m.clip_end[refs] - 1
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(torch.arange(n, device=dev), m.clip_start[refs].clone())
        history = env.observe().unsqueeze(1).repeat(1, hist, 1)
        env._obs = None
        initial = flatten_state(env.state())
        states = initial.new_empty((steps + 1, *initial.shape))
        states[0].copy_(initial)
        total = initial.new_zeros(n)
        shadow = _Replay(env, gate, refs)
        branches, executed = [], []
        lengths_gpu = gate.lengths
        for t in range(steps):
            decision = t % H == 0
            gate.evaluate_gate = decision
            h = torch.cat((history[:, 1:], env.observe().unsqueeze(1)), 1)
            g = m.goal(env.f, k)
            if mode == "gain_accuracy":
                # The unaltered CL87 rule decides BEFORE the shadow simulation.
                # True returns never enter the policy or its per-source ledger.
                action = gate(h, g)
                if decision:
                    origin = gate.trace[t, :, 1].long()
                    branches.append(shadow.paired(h, origin))
            else:
                action, pair = _oracle_action(gate, h, g, shadow, decision)
                if decision:
                    branches.append(pair)
            alive = ~env.done_eval
            out = env.step(action)
            # Audit against the matching arm of the actual trajectory. A/A drift
            # may reflect contact solver nondeterminism, even after exact restore.
            if decision:
                executed.append(torch.zeros_like(total))
            executed[-1].add_((gate.gamma ** (t % H)) * torch.where(
                t < lengths_gpu, out["terms"]["track"], 0.))
            total.add_(torch.where(alive, out["r"], 0.))
            states[t + 1].copy_(out["s1"])
            history = h
            env.f = torch.minimum(env.f, cap)
            if t % 2048 == 0:
                print(f"{mode}: {t}/{steps} 控制步，完成 {len(branches)} 个配对批次", flush=True)
        if int(gate.step) != steps or not env.done_eval.all() or not torch.isfinite(total).all():
            raise RuntimeError("主轨迹未通过完整性检查。")
        coarse = gate.trace[::H].detach().cpu()
        lengths = gate.lengths.cpu()
        valid = torch.arange(len(coarse))[:, None] * H < lengths[None]
        if not torch.equal(valid, coarse[:, :, 4].bool()):
            raise RuntimeError("有效区块与轨迹长度不匹配。")
        if mode == "gain_accuracy" and not torch.equal(
                coarse[1:, :, 7][valid[1:]], coarse[:-1, :, 1][valid[1:]]):
            raise RuntimeError("PGG 记账来源与上一边界的候选不一致。")
        capture.update(mode=mode, gamma=float(gate.gamma), names=list(m.names),
                       lengths=lengths.tolist(), trace=coarse.tolist(),
                       branches=torch.stack([torch.stack(row, -1) for row in branches]).cpu().tolist(),
                       executed_returns=torch.stack(executed).cpu().tolist(),
                       audit=shadow.audit, outer_cuda_graph=False)
        norm = total / (gate.lengths.float() * MAX_STEP_REWARD)
        return states, norm.cpu().tolist()


def _fraction(x, n):
    return x / n if n else None


def _metrics(rows, predictive):
    """Classify 'beneficial' (gain > 0) versus 'stay on trunk' (gain <= 0)."""
    n = len(rows)
    positive = sum(r["true_use"] for r in rows)
    agreed = sum(r["true_use"] == bool(r["held"]) for r in rows)
    regret = sum(abs(r["actual_gain"]) for r in rows if r["true_use"] != bool(r["held"]))
    result = dict(n=n, positive=positive, negative=n-positive,
                  positive_rate=_fraction(positive, n),
                  majority_rate=_fraction(max(positive, n-positive), n),
                  held_agreement=_fraction(agreed, n),
                  mean_decision_regret=_fraction(regret, n))
    if predictive:
        tp = sum(r["true_use"] and r["pred_use"] for r in rows)
        fp = sum(not r["true_use"] and r["pred_use"] for r in rows)
        tn, fn = n - positive - fp, positive - tp
        tpr, tnr = _fraction(tp, positive), _fraction(tn, n-positive)
        balanced = (tpr + tnr)/2 if tpr is not None and tnr is not None else None
        result.update(tp=tp, fp=fp, tn=tn, fn=fn, tpr=tpr, tnr=tnr,
                      balanced_accuracy=balanced, sign_accuracy=_fraction(tp+tn, n),
                      mae=_fraction(sum(abs(r["prediction"] - r["actual_gain"]) for r in rows), n))
    for key in ("positive_rate", "majority_rate", "held_agreement", "sign_accuracy", "balanced_accuracy"):
        if key in result:
            result[key+"_pct"] = 100 * result[key] if result[key] is not None else None
    return result


def summarize(report, capture, output_csv):
    """按动作和副本对齐计分。先按区块起点剔除已越界样本，再汇总同源、同窗的配对结果。"""
    predictive = capture["mode"] == "gain_accuracy"
    names, lengths = capture["names"], capture["lengths"]
    trace, pairs = capture["trace"], capture["branches"]
    executed = capture.get("executed_returns")
    if len(trace) != len(pairs) or len(trace) != (max(lengths) + H-1)//H:
        raise ValueError("配对批次数与动作时长不符。")
    rows = []
    used = trunk_only = missing = nonfinite = 0
    for b, block in enumerate(trace):
        t = b*H
        for i, length in enumerate(lengths):
            if t >= length:
                continue
            stage, source, _, held, boundary, computed, _, _ = block[i]
            width = min(H, length - t)
            if not boundary or not computed or held not in (0, source):
                raise ValueError("区块起点、候选与实际执行的来源不符。")
            used += width if held else 0
            if not source:
                trunk_only += 1
                continue
            replica, idx = divmod(i, len(names))
            name = names[idx]
            fail = report["per_clip"][name]["replicas"][replica]["first_failure_frame_1based"]
            pre = fail is None or t < int(fail)-1
            base, alt = pairs[b][i]
            gain = alt - base
            actual = executed[b][i] if executed is not None else None
            drift = abs(actual - (alt if held else base)) if actual is not None else None
            # CL87 computes the prediction at the NEXT boundary, for the source
            # saved now. The current row's delta belongs to a different window.
            prediction = None
            has_credit = t + H < length
            if predictive and has_credit:
                nxt = trace[b+1][i]
                if not (nxt[4] and nxt[5] and nxt[7] == source):
                    raise ValueError("下一边界未给本区块的候选记账。")
                prediction = nxt[2]
            finite = math.isfinite(gain) and (prediction is None or math.isfinite(prediction))
            if predictive and not has_credit:
                excluded = "no_next_boundary"
                missing += 1
            elif not finite:
                excluded = "nonfinite"
                nonfinite += 1
            else:
                excluded = ""
            pred_use = prediction > 0 if prediction is not None and math.isfinite(prediction) else None
            true_use = gain > 0 if math.isfinite(gain) else None
            if not predictive and bool(held) != bool(true_use):
                raise ValueError("真实收益决策与对应区块的仿真标签不一致。")
            rows.append(dict(clip=name, replica_0based=replica, frame_1based=t+1,
                             steps=width, stage_1based=int(stage)+1, origin=int(source), held=int(held),
                             trunk_return=base, candidate_return=alt, actual_gain=gain,
                             executed_return=actual, chosen_arm_abs_error=drift,
                             prediction=prediction, true_use=true_use, pred_use=pred_use,
                             correct=pred_use == true_use if predictive and not excluded else None,
                             pre_failure=pre, excluded=excluded, primary=pre and not excluded))
    total = sum(lengths)
    if "all_valid" in report:
        counts = report["all_valid"]
        if counts["steps"] != total or counts["patch_steps"] != used:
            raise ValueError("逐步调用记录与配对区块所覆盖的步数不一致。")
    all_valid = [r for r in rows if not r["excluded"]]
    primary = [r for r in all_valid if r["pre_failure"]]
    if not primary:
        raise RuntimeError("没有可用于主分析的配对样本。")
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output)
    audit = dict(capture["audit"])
    errors = sorted(r["chosen_arm_abs_error"] for r in primary
                    if r["chosen_arm_abs_error"] is not None and math.isfinite(r["chosen_arm_abs_error"]))
    if errors:
        audit.update(chosen_arm_n=len(errors), chosen_arm_mean_abs=sum(errors)/len(errors),
                     chosen_arm_max_abs=max(errors), chosen_arm_p95_abs=errors[math.ceil(.95*len(errors))-1])
    floor = max(1e-4, audit["first_block_aa_max_abs"])
    return dict(**_metrics(primary, predictive), mode=capture["mode"], paired_csv=output.name,
                gamma=capture["gamma"], horizon=H, steps=total, patch_steps=used,
                correction_share=used/total, audit=audit, outer_cuda_graph=False,
                threshold=0, score="discounted track, candidate minus trunk, valid transitions only",
                sample="pre-failure block start, nontrunk, finite" +
                       (", credited at next boundary" if predictive else ", clipped final block included"),
                nontrunk_proposals=len(rows), trunk_blocks=trunk_only, no_next_boundary=missing,
                nonfinite=nonfinite, post_failure_excluded=len(all_valid)-len(primary),
                all_starts=_metrics(all_valid, predictive),
                sensitivity_abs_gain_gt=floor,
                sensitivity=_metrics([r for r in primary if abs(r["actual_gain"]) > floor], predictive),
                by_origin={f"T{j}": _metrics([r for r in primary if r["origin"] == j], predictive)
                           for j in range(1, 7)})

