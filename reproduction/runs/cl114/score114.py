from pathlib import Path
import os,sys,time,json,torch,hashlib
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'cl76'),str(R/'cl43/impact'),str(R/'cl43/shared')]
import score76 as s76
import score38 as ev
import fold

class Actors(s76.Bank):
    def __init__(self,pi,z,n):
        fold.Shared.__init__(self,pi,z,n)
        self.origins=[0]+z['meta']['origins']
        self.m=m=len(z['patches'])
        self.lookup=torch.tensor([0]*7,device='cuda')
        self.slots=torch.arange(1,m+1,device='cuda')
        self.macs=0
        self.ranks={}
        for key,(a,d,b) in list(self.patch.items()):
            r=a.shape[0]//m
            self.patch[key]=(a.view(m,r,-1).contiguous(),
                 None if d is None else d.reshape(-1,m,r).permute(1,0,2).contiguous(),b)
            self.macs+=(a.numel()+(0 if d is None else d.numel()))//m
            self.ranks[key]=r if d is not None else None
        self.padded=torch.zeros(1,device='cuda',dtype=torch.long)
        self.trace=None
        self.idx=torch.arange(self.m+1,device='cuda').repeat_interleave(n)
        self.chronology=torch.arange(7,device='cuda')[None]
        self.step=torch.zeros(1,device='cuda',dtype=torch.long)
    def standardize(self,x,key,idx):
        m,v=self.norm[key]
        shift=m.index_select(0,idx)
        scale=(v.index_select(0,idx)+1e-4).sqrt()
        if x.ndim==3: shift,scale=shift[:,None],scale[:,None]
        return (x-shift)/scale
    def actor(self,h,g,idx):
        z=self.run(self.standardize(g,'goal_norm',idx),'enc',idx).tanh()
        a=self.run(torch.cat((z,self.standardize(h,'obs_norm',idx).flatten(1)),1),'dec',idx)
        return a+(g[:,self.pi.ref_off:self.pi.ref_off+29]-self.pi.ref_q0)/self.pi.ref_alpha
    def context(self,g):
        q=g.index_select(1,self.ids)
        s=self.stats
        u=q[None]-s['m'][:,None]
        t=(((u@s['P'])*u).sum(-1)+s['ld'][:,None])/(2*q.size(1))
        self.e.mul_(.996).add_((t-t.amin(0)).clamp(max=1.))
        return self.e.argmin(0)

import csv
NF=3
MODES=('dwell','vote')
def manifest(data):
    return {r['clip']:r['sha256'] for r in csv.DictReader((data/'manifest.csv').open())}
class Controller(Actors):
    def __init__(self,pi,z,n):
        super().__init__(pi,z,n)
        self.mp=z['meta']['rule']['route']
        self.lut=torch.tensor([self.origins.index(j) for j in self.mp],device='cuda')
        self.prev=torch.zeros(n,dtype=torch.long,device='cuda')
        self.age=torch.zeros_like(self.prev)
        self.mass=torch.zeros((self.m+1,n),device='cuda')
    def __call__(self,h,g):
        i=self.context(g)
        pred=self.lut.index_select(0,i)
        if MODE=='dwell':
            self.age.copy_(torch.where(pred==self.prev,self.age,0)+1)
            self.prev.copy_(pred)
            keep=self.age>=32
        else:
            # Pool all trunk contexts. Half-life of a proposal vote = 250 steps.
            self.mass.mul_(0.5**(1./250)).add_((self.idx.reshape(-1,len(i))==pred[None]).float())
            own=self.mass.gather(0,pred[None])[0]
            keep=2*own>self.mass.sum(0)
        idx=torch.where(keep,pred,0)
        out=self.actor(h,g,idx)
        self.trace.index_copy_(0,self.step,torch.stack((i,idx,pred),-1).float()[None])
        self.step.add_(1)
        return out
def summarize(r,valid,m):
    v=r.trace[valid].long()
    assert (r.lut[v[:,0]]==v[:,2]).all()
    assert ((v[:,1]==0)|(v[:,1]==v[:,2])).all()
    n=int((v[:,1]!=v[:,2]).sum())
    raw_swaps=int(((r.trace[1:,:,2]!=r.trace[:-1,:,2])&valid[1:]).sum())
    counts=torch.bincount(v[:,0],minlength=7).tolist()
    swaps=((r.trace[1:,:,1]!=r.trace[:-1,:,1])&valid[1:]).sum()
    return dict(raw_switches=raw_swaps,blocked=n,proposed_steps=torch.bincount(v[:,2],minlength=r.m+1).tolist(),ranks=r.ranks,extra_macs=r.macs,mapping=r.mp,counts=counts,origin_steps=torch.bincount(v[:,1],minlength=r.m+1).tolist(),actor_calls=1,switches=int(swaps))

def order_check(args,folder,train_folder):
    assert not args.mem_out and not args.mem_in and args.iteration==3500
    assert Path(train_folder).resolve()==(source/'tasks/T7').resolve()
    assert Path(folder).resolve()==Path((source/'all_dir').read_text().strip()).resolve()
    mm=manifest(source)
    assert len(mm)==40 and mm==manifest(R/'cl38')
    assert mm=={p.stem:fold.sha(p) for p in Path(folder).glob('*.csv')}
    assert fold.sha(source/'jacobian/T7/last.pt')==meta_src['base_sha']
    return mm

@torch.no_grad()
def main():
    global MODE,source,meta_src
    MODE=sys.argv.pop(1)
    dest=Path(sys.argv[sys.argv.index('--output')+1])
    ck=Path(sys.argv[sys.argv.index('--run_dir')+1])/'last.pt'
    assert not dest.exists() and MODE in MODES
    z=fold.restore(fold.load(ck))
    meta_src=z['meta']
    source=R/f"cl{meta_src['order']}"
    assert meta_src['arm']=='compact' and meta_src['rule']['mode']=='adaptive'
    ev.check_input=order_check
    meta=dict(route=MODE,origins=z['meta']['origins'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],source=fold.sha(__file__),
              manifest_order_sha256=fold.sha(source/'manifest.csv'),weights=z['meta'],uses_world_model=False,uses_sim_state=False,max_goal_lookahead=10)
    def simulate(env,m,pi,k,hist,refs,graph):
        runner=Controller(pi,z,len(refs))
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(43543)
            runner.error=0
            for side,n in [('enc',730),('dec',1022)]:
                runner.run(torch.randn(len(runner.idx),n,device='cuda'),side,runner.idx,True)
            meta['max_block_error']=runner.error
        runner.padded.zero_()
        steps=int(m.clip_len.max())-1
        runner.trace=torch.empty((steps,len(refs),NF),device='cuda')
        torch.cuda.synchronize()
        start=time.monotonic()
        out=ev.sc.simulate(env,m,runner,k,hist,refs,graph)
        torch.cuda.synchronize()
        meta['simulation_seconds']=time.monotonic()-start
        assert int(runner.step)==steps
        valid=torch.arange(steps,device='cuda')[:,None]<(m.clip_len[refs][None,:]-1)
        meta.update(summarize(runner,valid,m))
        assert int(valid.sum())==1764400
        meta.update(steps=int(valid.sum()))
        return out
    ev.simulate=simulate
    ev.main()
    a=json.loads(dest.read_text())
    a['cl114']=meta
    tmp=dest.with_suffix('.final')
    tmp.write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    print('CL114',MODE,a['strict_pass'],a['completion'],a['native_pass'],a['nonfinite'],flush=True)
if __name__=='__main__':main()
