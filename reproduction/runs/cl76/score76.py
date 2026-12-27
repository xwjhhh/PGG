"""CL76 sparse conditional evaluation. Only goal and observation feed the policy."""
from pathlib import Path
import os,sys,torch,triton,json
import torch.nn.functional as F
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'cl43/impact'),str(R/'cl43/shared')]
import sparse43 as sp
import fold
import score38 as ev
# 1-based inferred context -> teacher stage, 0 is trunk. No use of true labels.
routes={'all':[1,2,3,4,5,6,0],'base':[0,0,0,4,6,6,0],
        'no1':[0,2,3,4,5,6,0],'no123':[0,0,0,4,5,6,0],
        'off':[0]*7,'next':[2,3,4,5,6,0,0]}
def project(x,w,ids,starts):
    n,k=x.shape
    m,dim,k2=w.shape
    assert k2==k and w.is_contiguous() and x.is_contiguous()
    y=x.new_zeros((n,dim))
    sp._dispatch[(triton.cdiv(n,16),triton.cdiv(dim,64),m)](x,w,ids,starts,y,n,k,dim,16,64,64,num_warps=4)
    return y
class Bank(fold.Shared):
    def __init__(self,pi,z,n,routing):
        super().__init__(pi,z,n)
        self.origins=[0]+z['meta']['origins']
        self.m=m=len(z['patches'])
        self.lookup=torch.tensor([self.origins.index(i) for i in routing],device='cuda')
        self.slots=torch.arange(1,m+1,device='cuda')
        self.macs=0
        for key,(a,d,b) in list(self.patch.items()):
            r=a.shape[0]//m
            self.patch[key]=(a.view(m,r,-1).contiguous(),
                 None if d is None else d.reshape(-1,m,r).permute(1,0,2).contiguous(),b)
            self.macs+=(a.numel()+(0 if d is None else d.numel()))//m
        assert self.macs==3202816
        self.padded=torch.zeros(1,device='cuda',dtype=torch.long)
        self.trace=None
    def run(self,x,side,idx,check=False):
        gate=(idx[:,None]==self.slots[None,:]).bfloat16()
        if side=='enc':
            cnt=gate.int().sum(0)
            self.starts=torch.cat((idx.new_zeros(1),cnt.cumsum(0)))
            self.sorted=torch.argsort((idx+self.m)%(self.m+1))
            self.padded.add_(((cnt+15)//16*16).sum())
        x=x.bfloat16()
        for i,l in enumerate(getattr(self.pi,side)):
            if i%2:
                x=l(x)
                continue
            a,d,b=self.patch[f'{side}.{i}']
            y=project(x.contiguous(),a,self.sorted,self.starts)
            if d is not None:y=project(y,d,self.sorted,self.starts)
            if check:
                assert torch.count_nonzero(y[idx==0])==0
                for j in range(self.m):
                    keep=idx==j+1
                    expect=F.linear(x[keep],a[j])
                    if d is not None:expect=F.linear(expect,d[j])
                    self.error=max(self.error,float((expect-y[keep]).abs().max()))
                    assert torch.isfinite(y).all() and self.error<0.1,self.error
            x=l(x)+(y+gate@b)
        return x.float()
    def __call__(self,h,g):
        q=g.index_select(1,self.ids)
        s=self.stats
        u=q[None]-s['m'][:,None]
        t=(((u@s['P'])*u).sum(-1)+s['ld'][:,None])/(2*q.size(1))
        self.e.mul_(.996).add_((t-t.amin(0)).clamp(max=1.))
        which=self.e.argmin(0)
        idx=self.lookup.index_select(0,which)
        if self.trace is not None:
            self.trace.index_copy_(0,self.step,which[None,:].byte())
            self.step.add_(1)
        def norm(x,key):
            m,v=self.norm[key]
            shift=m.index_select(0,idx)
            scale=(v.index_select(0,idx)+1e-4).sqrt()
            if x.ndim==3:shift,scale=shift[:,None],scale[:,None]
            return (x-shift)/scale
        z=self.run(norm(g,'goal_norm'),'enc',idx).tanh()
        a=self.run(torch.cat((z,norm(h,'obs_norm').flatten(1)),1),'dec',idx)
        pi=self.pi
        return a+(g[:,pi.ref_off:pi.ref_off+29]-pi.ref_q0)/pi.ref_alpha
@torch.no_grad()
def main():
    route=sys.argv.pop(1)
    dest=Path(sys.argv[sys.argv.index('--output')+1])
    ck=Path(sys.argv[sys.argv.index('--run_dir')+1])/'last.pt'
    assert not dest.exists()
    z=fold.restore(fold.load(ck))
    meta=dict(route=route,mapping=routes[route],origins=z['meta']['origins'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],
              src=fold.sha(__file__),dispatcher=fold.sha(sp.__file__),weights=z['meta'])
    def simulate(env,m,pi,k,hist,refs,graph):
        runner=Bank(pi,z,len(refs),routes[route])
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(43543)
            runner.error=0
            idx=torch.arange(len(refs),device='cuda')%(runner.m+1)
            for side,n in [('enc',730),('dec',1022)]:
                runner.run(torch.randn(len(refs),n,device='cuda'),side,idx,True)
            meta['max_block_error']=runner.error
        runner.padded.zero_()
        steps=int(m.clip_len.max())-1
        runner.step=torch.zeros(1,device='cuda',dtype=torch.long)
        runner.trace=torch.empty((steps,len(refs)),device='cuda',dtype=torch.uint8)
        out=ev.sc.simulate(env,m,runner,k,hist,refs,graph)
        assert int(runner.step)==steps
        trace=runner.trace.long()
        valid=torch.arange(steps,device='cuda')[:,None]<(m.clip_len[refs][None,:]-1)
        active=runner.lookup[trace]
        counts=torch.bincount(active[valid],minlength=runner.m+1).tolist()
        per_clip={}
        for j,name in enumerate(m.names):
            r=trace[:int(m.clip_len[j])-1,j::len(m.names)]
            assert (r[:,0:1]==r).all()
            per_clip[name]=torch.bincount(r.flatten(),minlength=7).tolist()
        den=z['meta']['base_macs']
        meta.update(valid_counts=counts,step_count=sum(counts),tile_count=int(runner.padded),
            per_clip_predicted=per_clip,patch_macs=runner.macs,gate_macs=7*146*146,
            extra_mean=runner.macs/den*(1-counts[0]/sum(counts)),
            extra_tile=runner.macs/den*int(runner.padded)/trace.numel())
        return out
    ev.simulate=simulate
    ev.main()
    a=json.loads(dest.read_text())
    a['cl76']=meta
    tmp=dest.with_suffix('.final')
    tmp.write_text(json.dumps(a,indent=2,allow_nan=False))
    tmp.replace(dest)
    print(route,a['strict_pass'],a['completion'],meta['valid_counts'],meta['extra_mean'])
if __name__=='__main__':main()
