"""Use only T6 aggregate moments, the two trained weights and T7 current motion directory. No file identifiers at inference."""
import os,sys,hashlib,json,time,copy
from pathlib import Path
import numpy as np, torch
R=Path(__file__).resolve().parent; C=R.parent/'cl38'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def encode(x):
    # Symmetric 3-bit per block of 64, with an FP16 least squares scale.
    z=torch.nn.functional.pad(x.flatten(),(0,-x.numel()%64)).view(-1,64)
    u=(z.abs().amax(1,keepdim=True)/3.).clamp_min(1.e-8)
    for _ in range(3):
        a=(z/u).round().clamp(-3,3)
        u=((a*z).sum(1,True)/a.square().sum(1,True).clamp_min(1.)).clamp_min(1.e-8)
    q=((z/u).round().clamp(-3,3)+3).byte().numpy()
    b=np.packbits((q[:,:,None]>>np.arange(3,dtype=np.uint8))&1).copy()
    return torch.from_numpy(b),u.half()
def restore(new,delta):
    old={}
    for k,v in delta.items():
        if isinstance(v,tuple):
            b,u=v
            q=np.unpackbits(b.numpy()).reshape(-1,3)@np.array([1,2,4],dtype=np.uint8)
            d=((torch.from_numpy(q).view(-1,64).float()-3)*u.float()).flatten()
            v=new[k]+d[:new[k].numel()].view_as(new[k])
        old[k]=v
    return old
def fit():
    from blinkmimic.robot import get_robot
    from blinkmimic.motion import MotionLib
    from blinkmimic.kinematics import Kinematics
    robot=get_robot('g1')
    m=MotionLib.from_dir(str(C/'tasks/T7'),robot,Kinematics(robot,'cpu'),'cpu')
    assert len(m.names)==6 and all(n.startswith('fallAndGetUp') for n in m.names)
    p=C/'jacobian/T6/mem/joint.npz'
    assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
    with np.load(p) as z:
        mu,A=(torch.from_numpy(z[n]).double()[...,990:] for n in ('mu','factor'))
    X=torch.cat([m.goal(fid,10) for fid in torch.arange(m.num_frames).split(2048)]).double()
    # Keep the short and long ends of the standard goal preview.
    ids=torch.cat((torch.arange(73),torch.arange(657,730)))
    X=X[:,ids];A=A[:,ids];mu=mu[ids]
    S=A.T@A
    v=X.mean(0);V=(X-v).T@(X-v)/len(X)
    floor=.03*((S+V).diagonal()*.5).clamp_min(.0025)
    S+=torch.diag(floor);V+=torch.diag(floor)
    # Centered quadratic log-likelihood ratio, positive for current data.
    stats=dict(mu=mu.float(),v=v.float(),Po=S.inverse().float(),Pn=V.inverse().float(),
                  offset=(S.logdet()-V.logdet()).float(),ids=ids)
    score=logits(X.float(),stats)
    print('Current score quantiles',torch.quantile(score,torch.tensor([0.,.01,.1,.5,.9,1.])),float((score>0.).float().mean()))
    return stats
def logits(q,st):
    x=q-st['mu']
    y=q-st['v']
    return (((x@st['Po'])*x).sum(1)-((y@st['Pn'])*y).sum(1)+st['offset'])/(2*q.shape[1])
def build(name,folder):
    t=time.monotonic()
    oldp=C/'jacobian/T6/last.pt';newp=Path(folder)/'last.pt'
    old=torch.load(oldp,map_location='cpu',weights_only=False)['pi']
    ck=torch.load(newp,map_location='cpu',weights_only=False)
    assert ck['iteration']==3500 and Path(ck['args']['resume']).resolve()==oldp
    new=ck['pi']
    patch={k:encode(v-new[k]) if v.ndim==2 and v.shape[0]>32 else v.clone() for k,v in old.items()}
    gate=fit()
    out=R/name;out.mkdir(exist_ok=True)
    assert not (out/'last.pt').exists()
    ck['args']['log_dir']=str(out)
    meta=dict(name=name,base=sha(newp),previous=sha(oldp),source=sha(__file__),folder=str(folder),sec=time.monotonic()-t,
              stats=sha(C/'jacobian/T6/mem/joint.npz'),bits=3,cap=25,design='new policy exact, old compressed update, QDA from aggregate moments and T7')
    torch.save(dict(pi=new,args=ck['args'],iteration=3500,old39=patch,gate39=gate,meta=meta),out/'last.pt')
    meta.update(bytes=(out/'last.pt').stat().st_size,sha256=sha(out/'last.pt'),base_payload=sum(v.nbytes for v in new.values()))
    (out/'packet.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':build(*sys.argv[1:])
