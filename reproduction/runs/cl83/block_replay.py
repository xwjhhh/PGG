"""CL33 score.simulate with separate captures for planning and holding."""
import torch
from blinkmimic.mdp import flatten_state

def simulate_blocks(env, motion, pi, k, hist, refs, graph):
    """Run all frames, even after BlinkMimic termination, with no resets."""
    dev = motion.device
    n = env.N
    steps = int(motion.clip_len.max())
    cap = motion.clip_end[refs] - 1
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.reset(torch.arange(n, device=dev), motion.clip_start[refs].clone())
    history = env.observe().unsqueeze(1).repeat(1, hist, 1)
    env._obs = None
    pos, ep, prev = env.f, env.ep_step, env.a_prev
    initial = flatten_state(env.state())
    states = initial.new_empty((steps, *initial.shape))
    states[0].copy_(initial)
    t = torch.ones(1, device=dev, dtype=torch.long)

    from blinkmimic.mdp import MAX_STEP_REWARD
    total_r = torch.zeros(n,device=dev)
    def step():
        h = torch.cat((history[:, 1:], env.observe().unsqueeze(1)), 1)
        a = pi(h, motion.goal(env.f, k))
        alive = ~env.done_eval.clone()
        out = env.step(a)
        total_r.add_(torch.where(alive,out["r"],0.0))
        states.index_copy_(0, t, out["s1"].unsqueeze(0))
        t.add_(1)
        history.copy_(h)
        pos.copy_(torch.minimum(env.f, cap))
        ep.copy_(env.ep_step)
        prev.copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = pos, ep, prev

    # Each graph uses the same stable f, ep, prev, history, tick and simulation buffers.
    # Capture itself must not perform physics. Both captured graphs live until synchronization.
    period = getattr(pi, 'period', 8)
    if graph and steps>4:
        import warp as wp
        from mjlab.sim.sim_data import TorchArray
        for i in range(3):
            pi.evaluate_gate = i % period == 0
            step()
        torch.cuda.synchronize()
        old_setitem, old_graph = TorchArray.__setitem__, env.sim.use_cuda_graph
        env.sim.use_cuda_graph = False
        TorchArray.__setitem__ = lambda self, i, v: self._tensor.__setitem__(i, v)
        graphs = {}
        try:
            for decision in ([True,False] if period>1 else [True]):
                pi.evaluate_gate = decision
                cu = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cu, stream=torch.cuda.Stream(), capture_error_mode="thread_local"):
                    stream = wp.stream_from_torch(torch.cuda.current_stream())
                    with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                        wp.capture_begin(stream=stream, external=True)
                        try:
                            step()
                        finally:
                            kernels = wp.capture_end(stream=stream)
                graphs[decision] = (cu, kernels)
        finally:
            TorchArray.__setitem__, env.sim.use_cuda_graph = old_setitem, old_graph
        assert t.item()==4
        for i in range(3,steps-1):
            graphs[i % period == 0][0].replay()
    else:
        for i in range(steps-1):
            pi.evaluate_gate = i % period == 0
            step()
    torch.cuda.synchronize()
    assert int(t.item()) == steps
    assert torch.isfinite(total_r).all()
    norm=total_r/((motion.clip_len[refs]-1).float()*MAX_STEP_REWARD)
    return states,norm.cpu().tolist()


