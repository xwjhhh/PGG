"""Conditional grouped matmul. Sort tokens on GPU, launch only selected factor tiles."""
from pathlib import Path
import sys,torch,triton,triton.language as tl,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'shared'))
from fold import Shared,restore,load,sha,H,Policy,policy_kwargs,get_robot

@triton.jit
def _dispatch(X,W,IX,COUNTS,Y,N:tl.constexpr,K:tl.constexpr,OUT:tl.constexpr,
              BN:tl.constexpr, BK:tl.constexpr, BO:tl.constexpr):
    tile=tl.program_id(0)
    output=tl.program_id(1)*BO+tl.arange(0,BO)
    bank=tl.program_id(2)
    start=tl.load(COUNTS+bank)
    end=tl.load(COUNTS+bank+1)
    if start+tile*BN<end:
        position=start+tile*BN+tl.arange(0,BN)
        token=tl.load(IX+position,mask=position<end,other=0)
        acc=tl.zeros((BN,BO),dtype=tl.float32)
        for k in range(0,tl.cdiv(K,BK)):
            ii=tl.arange(0,BK)+BK*k
            x=tl.load(X+token[:,None]*K+ii[None,:],mask=(position[:,None]<end)&(ii[None,:]<K),other=0.)
            wt=tl.load(W+bank*OUT*K+output[:,None]*K+ii[None,:],mask=(output[:,None]<OUT)&(ii[None,:]<K),other=0.)
            acc=tl.dot(x,tl.trans(wt),acc)
        tl.store(Y+token[:,None]*OUT+output[None,:],acc.to(tl.bfloat16),mask=(position[:,None]<end)&(output[None,:]<OUT))

def project(x,weights,ids,starts):
    n,k=x.shape
    dim=weights.shape[1]
    assert weights.shape==(2,dim,k) and weights.is_contiguous() and x.is_contiguous()
    result=x.new_zeros((n,dim))
    _dispatch[(triton.cdiv(n,16),triton.cdiv(dim,64),2)](x,weights,ids,starts,result,n,k,dim,16,64,64,num_warps=4)
    return result

class Routed(Shared):
    def __init__(self,pi,z,n):
        super().__init__(pi,z,n)
        for name,(a,d,b) in list(self.patch.items()):
            r=a.shape[0]//2
            self.patch[name]=(a.view(2,r,-1).contiguous(),None if d is None else d.reshape(-1,2,r).permute(1,0,2).contiguous(),b)
        self.counts=torch.zeros(3,device='cuda',dtype=torch.long)
        self.padded=torch.zeros(1,device='cuda',dtype=torch.long)
    def run(self,x,side,gate):
        if side=='enc':
            ids=gate[:,0].long()+2*gate[:,1].long()
            cnt=gate.int().sum(0)
            self.starts=torch.cat((ids.new_zeros(1),cnt.cumsum(0)))
            self.ids_sorted=torch.argsort((ids+2)%3)
            self.counts+=torch.cat(((len(x)-cnt.sum()).view(1),cnt))
            self.padded.add_(((cnt+15)//16*16).sum())
        x=x.bfloat16()
        for i,l in enumerate(getattr(self.pi,side)):
            if i%2:
                x=l(x)
                continue
            a,d,b=self.patch[f'{side}.{i}']
            y=project(x.contiguous(),a,self.ids_sorted,self.starts)
            if d is not None:y=project(y,d,self.ids_sorted,self.starts)
            x=l(x)+(y+gate@b)
        return x.float()

@torch.no_grad()
def main():
    import score38 as ev
    dest=Path(sys.argv[sys.argv.index('--output')+1])
    ck=Path(sys.argv[sys.argv.index('--run_dir')+1])/'last.pt'
    z=restore(load(ck))
    meta={}
    def simulate(env,m,pi,k,hist,refs,graph):
        runner=Routed(pi,z,len(refs))
        # Numeric smoke test with all routes represented. No trajectory history used.
        with torch.random.fork_rng(devices=[0]):
            regular=Shared(pi,z,len(refs))
            route=torch.arange(len(refs),device='cuda')%3
            gate=torch.stack((route==1,route==2),1).bfloat16()
            torch.manual_seed(43543)
            worst=[]
            for side,n in [('enc',730),('dec',1022)]:
                u=torch.randn(len(refs),n,device='cuda')
                a=runner.run(u,side,gate)
                b=regular.run(u,side,gate)
                worst.append(float((a-b).abs().max()))
                assert torch.isfinite(a).all() and worst[-1]<.1,worst
            print('synthetic masked vs dispatched max deltas',worst,flush=True)
            meta['max_block_diff']=worst
            del regular
        runner.counts.zero_();runner.padded.zero_()
        result=ev.sc.simulate(env,m,runner,k,hist,refs,graph)
        counts=runner.counts.tolist()
        assert sum(counts)==(int(m.clip_len.max())-1)*len(refs),counts
        extra=z['meta']['batch_patch_macs']*.5/z['meta']['base_macs']
        meta.update(counts_including_padded_tails=counts,tiles_padded_count=runner.padded.item(),
          overhead_useful=float(extra*sum(counts[1:])/sum(counts)),overhead_row_pad=float(extra*runner.padded.item()/sum(counts)),
          overhead_max=extra,source=sha(__file__),used=sha(H/'shared.py'),restore=sha(H/'fold.py'))
        return result
    ev.simulate=simulate
    ev.main()
    d=json.loads(dest.read_text())
    d['adapter43']=meta
    dest.write_text(json.dumps(d,indent=2))
    print(meta)

if __name__=='__main__':main()
