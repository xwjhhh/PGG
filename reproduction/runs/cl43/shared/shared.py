"""CL43 shared trunk with banked residuals. Original CL38 evaluation."""
from pathlib import Path
import torch,sys,time,hashlib,json,numpy as np
import torch.nn.functional as F
H=Path(__file__).resolve().parent
R=H.parent.parent
C=R/'cl38'
sys.path.insert(0,str(C))
from blinkmimic.networks import Policy, policy_kwargs
from blinkmimic.robot import get_robot
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def nbytes(z):
    if isinstance(z,dict):return sum(nbytes(v) for v in z.values())
    if isinstance(z,(list,tuple)):return sum(nbytes(v) for v in z)
    return z.nbytes if isinstance(z,torch.Tensor) else 0

def teachers(t,b):
    pi=Policy(99,730,29,**policy_kwargs(b['args'],get_robot('g1')))
    pi.load_state_dict(b['pi']); pi.cuda().eval()
    path=C/f'jacobian/T{t}/mem/joint.npz'
    with np.load(path) as z:
        x=torch.from_numpy(z['mu'])+torch.randn(8192,256,generator=torch.Generator().manual_seed(43000+t))@torch.from_numpy(z['factor'])
    assert sha(path)==json.loads(path.with_suffix('.json').read_text())['sha256']
    x=x.cuda()
    o=pi.obs_norm(x[:,:990].reshape(-1,10,99)).flatten(1)
    h=pi.goal_norm(x[:,990:])
    for side in ('enc','dec'):
        if side=='dec':h=torch.cat((torch.tanh(h),o),dim=1)
        for i,layer in enumerate(getattr(pi,side)):
            if not i%2:yield f'{side}.{i}',h
            h=layer(h)

def build(name):
    t0=time.monotonic()
    kind,rank=name.split('_');rank=int(rank)
    assert kind in ('act','svd')
    basis=load(C/'jacobian/T7/last.pt')
    source=R/'cl39/mixlast/last.pt'
    store=load(R/'cl40/bank_mixlast/last.pt')
    assert store['prev']==sha(source)
    assert load(source)['meta']['base']==sha(C/'jacobian/T7/last.pt')
    st=dict(ids=load(source)['gate39']['ids'],stats=store['stats'])
    trunk={k:v.bfloat16() if k.startswith(('enc.','dec.')) else v for k,v in basis['pi'].items()}
    patches=[];diag=[]
    for t in (6,4):
        old=load(C/f'jacobian/T{t}/last.pt')
        p={k:v for k,v in old['pi'].items() if '_norm.' in k and not k.endswith('count')}
        for key,x in teachers(t,old):
            w=key+'.weight';b=key+'.bias'
            dw=old['pi'][w].cuda()-basis['pi'][w].cuda()
            db=old['pi'][b].cuda()-basis['pi'][b].cuda()
            y=F.linear(x,dw)
            if dw.size(0)<=32:
                a,d=dw,None
                fraction=1.
            else:
                z=y if kind=='act' else dw.T
                g=z.T@z; m=len(g)//2
                g=.5*(g+g.roll((m,m),(0,1)))
                _,u=torch.linalg.eigh(g)
                d=u[:,-rank:].contiguous()
                a=d.T@dw
                fraction=float((y@d).square().sum()/y.square().sum())
            diag.append(dict(t=t,layer=key,fraction=fraction,rank=a.size(0)))
            p[key]=(a.cpu().half(), d.cpu().half() if d is not None else None, db.cpu().half())
        patches.append(p)
    nbase=sum(v.numel() for k,v in trunk.items() if k.endswith('.weight'))
    nadd=sum(x.numel() for p in patches for key in p if not '_norm.' in key for x in p[key][:2] if x is not None)
    meta=dict(name=name,base_bytes=nbytes(trunk),patch_bytes=nbytes(patches),gate_bytes=nbytes(st),base_macs=nbase,batch_patch_macs=nadd,
              diag=diag,elapsed_s=time.monotonic()-t0,src=sha(__file__),base_sha=sha(C/'jacobian/T7/last.pt'))
    out=H/name;out.mkdir(exist_ok=True)
    args=dict(basis['args'],log_dir=str(out))
    with (out/'last.pt').open('xb') as f:torch.save(dict(pi=trunk,iteration=3500,args=args,patches=patches,gate=st,meta=meta),f)
    meta['bytes']=(out/'last.pt').stat().st_size
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
    print(name,meta['bytes'],nadd,meta['elapsed_s'])

class Shared:
    def __init__(self,pi,z,n):
        self.pi=pi
        pi.enc.bfloat16();pi.dec.bfloat16()
        self.stats={k:v.cuda() for k,v in z['gate']['stats'].items()}
        self.ids=z['gate']['ids'].cuda()
        self.e=torch.zeros(7,n,device='cuda')
        self.norm={}
        ps=z['patches']
        for side in ['goal_norm','obs_norm']:
            self.norm[side]=tuple(torch.stack([v[side+'.'+key] for v in (z['pi'],*ps)]).cuda() for key in ('mean','var'))
        self.patch={}
        for key in ps[0]:
            if '_norm.' in key:continue
            a,d,db=zip(*(p[key] for p in ps))
            aa=torch.cat(a).cuda().bfloat16()
            dd=torch.cat(d,dim=1).cuda().bfloat16() if d[0] is not None else None
            bb=torch.stack(db).cuda().bfloat16()
            self.patch[key]=(aa,dd,bb)
    def run(self,x,side,gate):
        x=x.bfloat16()
        for i,l in enumerate(getattr(self.pi,side)):
            if i%2:x=l(x);continue
            a,d,b=self.patch[f'{side}.{i}']
            p=F.linear(x,a).view(len(x),2,-1)*gate.unsqueeze(2)
            q=F.linear(p.flatten(1),d) if d is not None else p.sum(1)
            x=l(x)+(q+gate@b)
        return x.float()
    def __call__(self,h,g):
        q=g.index_select(1,self.ids)
        s=self.stats; u=q[None]-s['m'][:,None]
        t=(((u@s['P'])*u).sum(-1)+s['ld'][:,None])/(2*q.size(1))
        self.e.mul_(.996).add_((t-t.amin(0)).clamp(max=1.))
        age=6-self.e.argmin(0)
        idx=torch.where(age==3,2,torch.where((age==1)|(age==2),1,0))
        gate=torch.stack([idx==1,idx==2],dim=1).bfloat16()
        def norm(x,key):
            m,v=self.norm[key]
            shift=m.index_select(0,idx);scale=(v.index_select(0,idx)+1e-4).sqrt()
            if x.ndim==3:shift,scale=shift[:,None],scale[:,None]
            return (x-shift)/scale
        z=self.run(norm(g,'goal_norm'),'enc',gate).tanh()
        o=norm(h,'obs_norm').flatten(1)
        a=self.run(torch.cat((z,o),1),'dec',gate)
        pi=self.pi
        return a+(g[:,pi.ref_off:pi.ref_off+29]-pi.ref_q0)/pi.ref_alpha

@torch.no_grad()
def evaluate():
    import score38 as ev
    dest=Path(sys.argv[sys.argv.index('--output')+1])
    z=load(dest.parent/'last.pt')
    meta=z['meta']
    def simulate(env,m,pi,k,hist,refs,graph):
        s=Shared(pi,z,len(refs))
        return ev.sc.simulate(env,m,s,k,hist,refs,graph)
    ev.simulate=simulate
    ev.main()
    d=json.loads(dest.read_text())
    d['adapter43']=dict(meta=meta,score_source=sha(__file__))
    dest.write_text(json.dumps(d,indent=2))
if __name__=='__main__':
    with torch.no_grad():
        if sys.argv[1]=='build':build(sys.argv[2])
        else:evaluate()
