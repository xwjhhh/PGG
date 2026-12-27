"""实验 01、03、05–07 的调用规则。比较严格通过率、完成度、调用占比和切换次数。
沿用 CL87 共享权重、路由特征、世界模型与控制接口。仅 task_id 可以读取动作标签。
"""
import torch

DIRECT = {
    "always": [1, 2, 3, 4, 5, 6, 0],
    "never": [0] * 7,
    "hindsight": [0, 0, 0, 4, 6, 6, 0],
    "fixed456": [0, 0, 0, 4, 5, 6, 0],
}
PREDICT = {"stay", "return", "single", "h8", "h16", "no_xi", "gain_accuracy"}
METHODS = set(DIRECT) | PREDICT | {"task_id", "reference", "dwell", "true_gate", "joint"}


def update_credit(credit, observed, boundary, delta, single):
    """每个环境、每个来源独立记账。single 仅保留该来源最近一次有效值。"""
    valid = boundary & (observed > 0) & torch.isfinite(delta)
    column = observed[:, None]
    if single:
        old = credit.gather(1, column).squeeze(1)
        credit.scatter_(1, column, torch.where(valid, delta, old)[:, None])
    else:
        credit.scatter_add_(1, column, torch.where(valid, delta, 0.)[:, None])


def controller_type(cl):
    class Controller(cl.BenefitGate):
        def __init__(self, method, pi, weights, wm, env, gamma, refs, labels):
            super().__init__(pi, weights, len(refs), "all", wm, env, gamma, refs)
            self.method, self.refs = method, refs
            self.labels = labels
            self.age = torch.zeros_like(refs)
            self.previous = torch.full_like(refs, -1)
            if method in DIRECT:
                self.mapping = refs.new_tensor(DIRECT[method])

        def propose(self, g):
            u = g.index_select(1, self.ids)[None] - self.stats["m"][:, None]
            cost = (((u @ self.stats["P"]) * u).sum(-1) + self.stats["ld"][:, None]) / (2 * u.size(-1))
            self.e.mul_(.996).add_((cost - cost.amin(0)).clamp(max=1.))
            stage = self.e.argmin(0)
            if self.method == "reference":
                # 只使用参考。瞬时最优与历史候选一致，且优于当前主干对应的 T7。
                self.agree = (stage == cost.argmin(0)) & (cost.amin(0) < cost[6])
            return stage, self.lookup.index_select(0, stage)

        def imagine_track_return(self, S, h, prev, xi, frame, origin, first_action, patched):
            if self.method == "no_xi":
                xi = self.env.layout.center.expand_as(xi)
            return super().imagine_track_return(S, h, prev, xi, frame, origin, first_action, patched)

        def choose_direct(self, stage, origin, boundary):
            if self.method in DIRECT:
                return self.mapping.index_select(0, stage)
            if self.method == "task_id":
                return self.labels
            if self.method == "dwell":
                self.age.copy_(torch.where(stage == self.previous, self.age, 0) + 1)
                self.previous.copy_(stage)
                return torch.where(self.age >= 32, origin, 0)
            if self.method == "reference":
                return torch.where(boundary, torch.where(self.agree, origin, 0), self.held)
            raise ValueError(self.method)

        def __call__(self, h, g):
            # 调用论文原实现。仅 single 改变累积操作，h8/h16 改变 cl.H 与 PATCH_STEPS。
            if self.method in PREDICT and self.method != "single":
                return super().__call__(h, g)
            stage, origin = self.propose(g)
            boundary = (self.env.ep_step.remainder(32) == 0) & (self.env.ep_step < self.lengths)
            delta = torch.zeros_like(stage, dtype=torch.float32)
            observed = torch.zeros_like(stage)
            evidence = torch.zeros_like(delta)
            computed = torch.zeros_like(boundary)
            if self.method != "single":
                self.held.copy_(self.choose_direct(stage, origin, boundary))
            elif self.evaluate_gate:
                now = (*self.env.state(), h, self.env.a_prev, self.env.xi, self.env.f, origin)
                if self.cache is None:
                    self.cache = tuple(v.clone() for v in now)
                else:
                    state = self.cache[:-5]
                    ph, pa, px, pf, observed = self.cache[-5:]
                    observed = observed.clone()
                    pg = self.motion.goal(pf, 10)
                    args = (state, ph, pa, px, pf, observed)
                    base = self.imagine_track_return(*args, self.pi(ph, pg), False)
                    alt = self.imagine_track_return(*args, self.candidate_action(ph, pg, observed), True)
                    delta = alt - base
                    for old, new in zip(self.cache, now):
                        old.copy_(new)
                update_credit(self.credit, observed, boundary, delta, True)
                evidence = self.credit.gather(1, origin[:, None]).squeeze(1)
                use = (origin > 0) & (evidence > 0) & torch.isfinite(delta)
                self.held.copy_(torch.where(boundary, torch.where(use, origin, 0), self.held))
                computed = torch.ones_like(boundary)
            action = self.candidate_action(h, g, self.held)
            row = torch.stack([stage.float(), origin.float(), delta, self.held.float(),
                               boundary.float(), computed.float(), evidence, observed.float()], dim=-1)
            self.trace.index_copy_(0, self.step, row.unsqueeze(0))
            self.step.add_(1)
            return action
    return Controller


def trace_metrics(runner, names):
    """逐片统计所有有效物理控制步。排除补齐帧，包含首次失败后的真实控制步。"""
    trace = runner.trace
    assert int(runner.step) == len(trace) and torch.isfinite(trace[:, :, [0, 1, 3]]).all()
    stage, held = trace[:, :, 0].long(), trace[:, :, 3].long()
    valid = torch.arange(len(trace), device=trace.device)[:, None] < runner.lengths[None]
    if runner.method in PREDICT:
        assert not held[:32].any()
    details, counts = {}, {}
    for j, name in enumerate(names):
        m = valid[:, j::len(names)]
        details[name] = torch.bincount(stage[:, j::len(names)][m], minlength=7).tolist()
        counts[name] = torch.bincount(held[:, j::len(names)][m], minlength=7).tolist()
    total = int(valid.sum())
    used = int(((held != 0) & valid).sum())
    switches = int(((held[1:] != held[:-1]) & valid[1:]).sum())
    return dict(per_clip_predicted=details, per_clip_executed=counts,
                all_valid=dict(steps=total, patch_steps=used, trunk_steps=total-used, switches=switches),
                correction_share=used / total)

