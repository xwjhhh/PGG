"""CL87: retrospective 32-step paired evaluation with the ordinary ten-frame preview."""
from pathlib import Path
import os, sys, json, time, hashlib, torch

D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'cl83'),str(R/'cl76'),str(R/'cl43/impact'),str(R/'cl43/shared')]
import score76 as s76
import score38 as ev
import fold
import block_replay
from block_replay import simulate_blocks
from blinkmimic.networks import WorldModel
from blinkmimic.dr import XiLayout
from blinkmimic.env import CONTROL_DT

ROUTES=s76.routes
H=32
PATCH_STEPS=int(os.environ["PATCH_STEPS"])
assert PATCH_STEPS in (8,32)
PERIOD=int(os.environ.get("DECISION_PERIOD", "8"))
assert PERIOD==32
# CL76 rolling counts for exactly these 40 clips and four physical replicas.
# Used only for post-rollout assertions, never to choose actions.
EXPECTED={'all':[198288,660076,200116,106600,104396,258508,236416],
          'base':[1165080,0,0,0,104396,0,494924]}
EXPECTED_CLIP_HASH='100a8272df82fe363c67e4f0c18c658310b5ca63876d5111e3de2a875efc4143'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class BenefitGate(s76.Bank):
    def __init__(self,pi,z,n,route,wm,env,gamma,refs):
        super().__init__(pi,z,n,ROUTES[route])
        self.wm,self.env,self.gamma=wm,env,gamma
        self.motion=env.motion
        self.cap=self.motion.clip_end[refs]  # Last valid reference frame, inclusive.
        self.lengths=self.motion.clip_len[refs]-1
        self.held=torch.zeros(n,device='cuda',dtype=torch.long)
        self.period=PERIOD
        self.evaluate_gate=True  # Set by the two-graph replay driver during capture.
        self.step=torch.zeros(1,device='cuda',dtype=torch.long)
        self.trace=torch.empty((int(self.lengths.max()),n,8),device='cuda')
        self.credit=torch.zeros((n,7),device='cuda',dtype=torch.float32)
        self.cache=None
        assert self.ids.numel()==146

    def norm_input(self,x,key,idx):
        mean,var=self.norm[key]
        shift=mean.index_select(0,idx)
        scale=(var.index_select(0,idx)+1e-4).sqrt()
        if x.ndim==3:shift,scale=shift[:,None],scale[:,None]
        return (x-shift)/scale

    def candidate_action(self,h,g,idx):
        z=self.run(self.norm_input(g,'goal_norm',idx),'enc',idx).tanh()
        o=self.run(torch.cat((z,self.norm_input(h,'obs_norm',idx).flatten(1)),1),'dec',idx)
        return o+(g[:,self.pi.ref_off:self.pi.ref_off+29]-self.pi.ref_q0)/self.pi.ref_alpha

    def imagine_track_return(self,S,h,prev,xi,frame,origin,first_action,patched):
        history=h
        state=S
        previous=prev
        total=torch.zeros(len(h),device=h.device,dtype=torch.float32)
        discount=1.0
        cap=self.cap
        xi_n=self.env.layout.normalize(xi)
        for k in range(H):
            f=torch.minimum(frame+k,cap)
            f1=torch.minimum(f+1,cap)
            goal=self.motion.goal(f,10)
            if k==0:
                action=first_action
            elif patched and k<PATCH_STEPS:
                action=self.candidate_action(history,goal,origin)
            else:
                action=self.pi(history,goal)
            nxt=self.wm.step(state,action,previous,xi_n)
            _,parts=self.env.mdp.reward(nxt,f1,action,previous,terms=True)
            # Score the final transition to clip_end once. Ignore subsequent padding.
            valid=(frame+k<cap)
            total=total+discount*torch.where(valid,parts['track'],0.)
            if k<H-1:
                obs=self.env.mdp.obs(nxt,action,xi,f1)
                history=torch.cat((history[:,1:],obs[:,None]),dim=1)
            state,previous=nxt,action
            discount=discount*self.gamma
        return total


    def __call__(self,h,g):
        # Reference-only CL76 evidence is updated on every physical frame.
        u=g.index_select(1,self.ids)[None]-self.stats['m'][:,None]
        cost=(((u@self.stats['P'])*u).sum(-1)+self.stats['ld'][:,None])/(2*u.size(-1))
        self.e.mul_(.996).add_((cost-cost.amin(0)).clamp(max=1.))
        stage=self.e.argmin(0)
        origin=self.lookup.index_select(0,stage)
        boundary=(self.env.ep_step.remainder(PERIOD)==0)&(self.env.ep_step<self.lengths)

        # Python dispatch only distinguishes two static graph captures, never tensor values.
        if self.evaluate_gate:
            # The very first live step runs eagerly before graph capture.
            # The graph reads only tensors copied at the previous boundary.
            now=(*self.env.state(),h,self.env.a_prev,self.env.xi,self.env.f,origin)
            if self.cache is None:
                self.cache=tuple(x.clone() for x in now)
                delta=torch.zeros_like(stage,dtype=torch.float32)
                observed=torch.zeros_like(stage)
            else:
                past=self.cache
                S,ph,pa,px,pf,observed=past[:-5],*past[-5:]
                pg=self.motion.goal(pf,10)
                trunk=self.pi(ph,pg)
                patch=self.candidate_action(ph,pg,observed)
                args=(S,ph,pa,px,pf,observed)
                base=self.imagine_track_return(*args,trunk,False)
                cand=self.imagine_track_return(*args,patch,True)
                delta=cand-base
                observed=observed.clone()
                for buf,val in zip(self.cache,now):
                    buf.copy_(val)
            inc=torch.where(boundary&(observed>0)&torch.isfinite(delta),delta,0.)
            self.credit.scatter_add_(1,observed[:,None],inc[:,None])
            evidence=self.credit.gather(1,origin[:,None]).squeeze(1)
            accept=boundary&(origin>0)&torch.isfinite(delta)&(evidence>0)
            choice=torch.where(accept,origin,0)
            self.held.copy_(torch.where(boundary,choice,self.held))
            out=self.candidate_action(h,g,self.held)
            computed=torch.ones_like(boundary)
        else:
            # Slot zero follows CL76's trunk-only path. Recompute the action from
            # live physical observations, never replay imagined actions.
            out=self.candidate_action(h,g,self.held)
            delta=torch.zeros_like(stage,dtype=torch.float32)
            evidence=torch.zeros_like(delta)
            observed=torch.zeros_like(stage)
            computed=torch.zeros_like(boundary)
        row=torch.stack((stage.float(),origin.float(),delta,self.held.float(),
                         boundary.float(),computed.float(),evidence,observed.float()),dim=-1)
        self.trace.index_copy_(0,self.step,row.unsqueeze(0))
        self.step.add_(1)
        return out


@torch.no_grad()
def load_wm():
    path=R/'cl38/jacobian/T7/last.pt'
    ck=fold.load(path); args=ck['args']; robot=fold.get_robot('g1')
    xi=XiLayout(robot,'cuda:0')
    wm=WorldModel(robot.num_joints,xi.dim,use_prev_action=robot.has_action_delay,
        hidden=tuple(int(v) for v in args['wm_hidden'].split(',')),
        structured=bool(args['wm_structured']),dt=CONTROL_DT).cuda().eval()
    wm.load_state_dict(ck['wm'],strict=True)
    for p in wm.parameters():p.requires_grad_(False)
    return wm,dict(checkpoint=str(path),sha256=sha(path),params=sum(p.numel() for p in wm.parameters()),
                   bytes=fold.nbytes(ck['wm']),gamma=float(args['gamma']),
                   source=sha(sys.modules[WorldModel.__module__].__file__))


def strict_world_mask(report,motion):
    """Boolean (time, world) mask for real states before each world's first strict failure."""
    nclip=len(motion.names); steps=int(motion.clip_len.max())-1
    mask=torch.zeros((steps,nclip*4),dtype=torch.bool,device='cuda')
    for j,name in enumerate(motion.names):
        replicas=report['per_clip'][name]['replicas']
        for rep,row in enumerate(replicas):
            world=rep*nclip+j
            length=int(motion.clip_len[j])-1
            fail=row['first_failure_frame_1based']
            cutoff=length if fail is None else max(0,int(fail)-1)
            if cutoff:mask[:cutoff,world]=True
    valid=torch.arange(steps,device='cuda')[:,None]<(motion.clip_len[torch.arange(nclip,device='cuda').repeat(4)][None,:]-1)
    return mask&valid



def summarize(report,runner,route):
    trace=runner.trace
    motion=runner.motion
    stage=trace[:,:,0].long()
    origin=trace[:,:,1].long()
    delta=trace[:,:,2]
    held=trace[:,:,3].long()
    boundary=trace[:,:,4].bool()
    computed=trace[:,:,5].bool()
    t=torch.arange(len(trace),device='cuda')[:,None]
    valid=t<runner.lengths[None]
    pre=strict_world_mask(report,motion)
    assert torch.equal(computed,(t%PERIOD==0).expand_as(computed))
    assert torch.equal(boundary,computed&valid)
    assert torch.equal(origin,runner.lookup[stage])
    counts=torch.bincount(origin[valid],minlength=7).tolist()
    assert counts==EXPECTED[route],(route,counts,EXPECTED[route])
    pred={}
    for j,name in enumerate(motion.names):
        rows=stage[:int(motion.clip_len[j])-1,j::len(motion.names)]
        assert (rows[:,0:1]==rows).all()
        pred[name]=torch.bincount(rows.flatten(),minlength=7).tolist()
    signature=hashlib.sha256(json.dumps(pred,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert signature==EXPECTED_CLIP_HASH,signature
    proposal=boundary&(origin>0)
    evidence=trace[:,:,6]
    observed=trace[:,:,7].long()
    assert (observed[:PERIOD]==0).all()
    assert torch.equal(observed[PERIOD:][boundary[PERIOD:]],origin[:-PERIOD][boundary[PERIOD:]])
    assert (held[:PERIOD]==0).all()
    accepted=proposal&torch.isfinite(delta)&(evidence>0)
    # Reconstruct per-episode, per-proposal sums independently in fp64 for auditing.
    for j in range(1,7):
        take=boundary&(observed==j)&torch.isfinite(delta)
        ref=torch.where(take,delta,0.).double().cumsum(0)
        mask=proposal&(origin==j)
        assert torch.allclose(evidence[mask].double(),ref[mask],rtol=1e-4,atol=1e-4)
    assert (runner.credit[:,0]==0).all()
    expected=torch.where(accepted,origin,0)[::PERIOD].repeat_interleave(PERIOD,dim=0)[:len(trace)]
    assert torch.equal(held[valid],expected[valid])
    switches=torch.zeros_like(valid)
    switches[1:]=(held[1:]!=held[:-1])&valid[1:]
    assert not (switches&~boundary).any()

    def totals(mask):
        return dict(steps=int(mask.sum()),boundaries=int((boundary&mask).sum()),
            credited_blocks=int((mask&boundary&(observed>0)).sum()),
            proposal_decisions=int((proposal&mask).sum()),accepted_decisions=int((accepted&mask).sum()),
            nonfinite_proposal_gains=int((proposal&mask&~torch.isfinite(delta)).sum()),
            patch_steps=int((mask&(held>0)).sum()),trunk_steps=int((mask&(held==0)).sum()),
            held_patch_steps_excluding_boundaries=int((mask&~boundary&(held>0)).sum()),
            switches=int((switches&mask).sum()),
            switch_to_trunk=int((switches&mask&(held==0)).sum()),
            switch_to_patch=int((switches&mask&(held>0)).sum()))

    origin_summaries=[]
    for j in range(7):
        routed=valid&(origin==j)
        proposed=proposal&routed
        accepted_j=accepted&routed
        used=valid&(held==j)
        finite=boundary&(observed==j)&torch.isfinite(delta)&(observed>0)
        def mean_gain(mask):
            values=delta[finite&mask]
            return float(values.mean()) if values.numel() else None
        origin_summaries.append(dict(origin=j,routed_steps=int(routed.sum()),
            boundary_steps=int((boundary&routed).sum()),proposed_decisions=int(proposed.sum()),
            accepted_decisions=int(accepted_j.sum()),held_steps=int(used.sum()),
            held_steps_excluding_boundaries=int((used&~boundary).sum()),
            pre_failure_proposed_decisions=int((pre&proposed).sum()),
            pre_failure_accepted_decisions=int((pre&accepted_j).sum()),
            pre_failure_held_steps=int((pre&used).sum()),switches_into=int((used&switches).sum()),
            pre_failure_switches_into=int((pre&used&switches).sum()),
            mean_predicted_track_gain=mean_gain(valid),mean_pre_failure_predicted_track_gain=mean_gain(pre)))
    report_gates={}
    for j,name in enumerate(motion.names):
        sl=slice(j,None,len(motion.names))
        mask=pre[:,sl]
        report_gates[name]=dict(valid_pre=int(mask.sum()),pre_switches=int((switches[:,sl]&mask).sum()),
            pre_use=torch.bincount(held[:,sl][mask],minlength=7).tolist(),
            first_400_pre_use=torch.bincount(held[:400,sl][mask[:400]],minlength=7).tolist())
    calls=int(computed.sum())-computed.shape[1]
    return dict(clip_gates=report_gates,valid_counts=counts,per_clip_predicted=pred,cl76_clip_hash=signature,
        all_valid=totals(valid),pre_failure=totals(pre),origin_summaries=origin_summaries,
        padded_decision_worlds=calls,actual_world_model_state_predictions=2*H*calls,
        actual_policy_evaluations=2*H*calls+computed.numel(),
        cache_bytes_per_world=sum(x.numel()*x.element_size() for x in runner.cache)//len(runner.held),
        real_control_world_steps_including_padding=computed.numel())


@torch.no_grad()
def main():
    route=sys.argv.pop(1)
    if route not in EXPECTED:
        raise ValueError('route must be all or base')
    dest=Path(sys.argv[sys.argv.index('--output')+1])
    assert not dest.exists()
    run_dir=Path(sys.argv[sys.argv.index('--run_dir')+1])
    ck=fold.restore(fold.load(run_dir/'last.pt'))
    assert ck['meta']['origins']==list(range(1,7)),ck['meta']['origins']
    wm,wmmeta=load_wm()
    meta=dict(route=route,mapping=ROUTES[route],origins=ck['meta']['origins'],
              gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),source=sha(__file__),weights=ck['meta'],wm=wmmeta,
              block_replay_sha256=sha(block_replay.__file__),router_sha256=sha(s76.__file__),
              gate='Record paired gain for the previous boundary and choose by sum for the currently proposed origin.',
              horizon=H,commit_steps=PERIOD,gamma=wmmeta['gamma'],threshold=0.0,
              router_feature_count=146,clip_end_inclusive=True,mask_surplus_rewards=True,
              actor_forward_calls_per_full_block=2*H+PERIOD,world_model_state_predictions_per_full_block=2*H,
              world_model_branches=2,patch_steps_in_candidate_prediction=PATCH_STEPS,return_to_trunk_steps=H-PATCH_STEPS,retrospective_delay=PERIOD,max_goal_lookahead=10,paired_goal_lookahead=41-PERIOD,uses_simulator_state_and_xi=True,credit_bytes_per_world=28)
    captured={}
    def simulate(env,m,pi,k,hist,refs,graph):
        runner=BenefitGate(pi,ck,len(refs),route,wm,env,wmmeta['gamma'],refs)
        runner.error=0
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(43543)
            idx=torch.arange(len(refs),device='cuda')%(runner.m+1)
            for side,nin in [('enc',730),('dec',1022)]:
                runner.run(torch.randn(len(refs),nin,device='cuda'),side,idx,True)
            meta['max_block_error']=runner.error
        runner.padded.zero_()
        torch.cuda.synchronize()
        t0=time.perf_counter()
        states,norm=simulate_blocks(env,m,runner,k,hist,refs,graph)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t0
        assert int(runner.step)==len(runner.trace)
        meta['gate_simulation_seconds']=elapsed
        meta['gate_seconds_per_valid_control_step']=elapsed/int(runner.lengths.sum())
        meta['trace_bytes']=runner.trace.numel()*runner.trace.element_size()
        captured['runner']=runner
        return states,norm
    ev.simulate=simulate
    ev.main()
    report=json.loads(dest.read_text())
    meta.update(summarize(report,captured['runner'],route),
        full_pass_count=report['strict_pass'],full_total=report['total'],completion=report['completion'],
        source_strict_audit=report['audit'],nonfinite=report['nonfinite'],
        policy_weight_sha256=report['weights_sha256'],scorer_sha256=report['scorer_sha256'])
    report['cl87']=meta
    tmp=dest.with_suffix('.cl87.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    print('CL87',route,report['strict_pass'],report['completion'],meta['all_valid'],flush=True)


if __name__=='__main__':
    main()
