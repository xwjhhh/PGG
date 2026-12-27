"""CL110 | Update only live patches. No research bank access."""
from pathlib import Path
import sys,json,csv,torch,os
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'cl47'),str(R/'cl38/jacobian_src/src')]
import numpy as np
import stream47 as s
from stream47 import b,fold
def st(src,t): return src/('common' if t==1 else 'jacobian')/f'T{t}'
def ck(src,t):return st(src,t)/'last.pt'
def gate_update(src,t,means,covs):
    # Each class can be recovered from two consecutive cumulative statistics.
    ids=torch.cat((torch.arange(73),torch.arange(657,730)))
    idx=ids+990
    hi=torch.maximum(idx[:,None],idx[None,:])
    ix=hi*(hi+1)//2+torch.minimum(idx[:,None],idx[None,:])
    def projected(j):
        p=st(src,j)/'mem/moments.npz'
        meta=json.loads(p.with_suffix('.json').read_text())
        assert meta['stage']==j and meta['sha256']==b.sha(p)
        with np.load(p) as z:return j*torch.from_numpy(z['mean'])[idx],j*torch.from_numpy(z['lower'])[ix]
    m,v=projected(t)
    if t>1:
        pm,pv=projected(t-1)
        m=m-pm
        v=v-pv
    means.append(m)
    covs.append(v-torch.outer(m,m))
    return dict(ids=ids,stats=b.qda_stats(means,covs))

def strength(src,t,mode):
    # T1 starts from random weights: cannot measure the transfer deficit.
    rows=list(csv.DictReader((st(src,t)/'train_log.csv').open()))
    assert len(rows)==10 and int(rows[-1]['iteration'])==500*t
    a=float(rows[0]['term_frac'])
    q=float(rows[-1]['ep_ret_norm'])
    assert 0<=a<=1 and 0<=q<=1
    return dict(early_term=a,final_return=q,priority=a*q)

import torch.nn.functional as F
def components(base,old,joint,t,mode):
    assert b.sha(joint)==json.loads(joint.with_suffix('.json').read_text())['sha256']
    gen=torch.Generator().manual_seed(43000+t-1)
    with np.load(joint) as z:
        x=(torch.from_numpy(z['mu'])+torch.randn(8192,256,generator=gen)@torch.from_numpy(z['factor'])).cuda()
    pi=s.Policy(99,730,29,**s.policy_kwargs(old['args'],s.get_robot('g1')))
    pi.load_state_dict(old['pi']);pi.cuda().eval()
    obs=pi.obs_norm(x[:,:990].reshape(-1,10,99)).flatten(1)
    h=pi.goal_norm(x[:,990:])
    patch={k:v for k,v in old['pi'].items() if '_norm.' in k and not k.endswith('count')}
    xs={};zs={}
    with torch.enable_grad():
        for side in ('enc','dec'):
            if side=='dec':h=torch.cat((h.tanh(),obs),dim=1)
            for i,layer in enumerate(getattr(pi,side)):
                k=f'{side}.{i}'
                if i%2==0:xs[k]=h.detach()
                h=layer(h)
                if i%2==0 and h.shape[1]>32:zs[k]=h
        # Random signed outputs yield an unbiased diagonal of the policy Jacobian Gram matrix.
        sign=torch.randint(0,2,h.shape,generator=gen).float().mul_(2).sub_(1).cuda()
        grads=dict(zip(zs,torch.autograd.grad((h*sign).sum(),list(zs.values()))))
    sym=b.symmetries(base['args'])
    parts={}
    for k,x in xs.items():
        w=k+'.weight';bias=k+'.bias'
        dw=(old['pi'][w]-base['pi'][w]).cuda()
        db=(old['pi'][bias]-base['pi'][bias]).half()
        if len(dw)<=32:
            patch[k]=(dw.cpu().half(),db)
            continue
        y=F.linear(x,dw)
        sens=grads[k].square().mean(0)
        m=len(sens)//2
        sens=(sens+sens.roll(m))*.5
        if mode=='spectral':sens=torch.ones_like(sens)
        scale=(sens+.01*sens.mean()).sqrt()
        # Work on paired coordinates. Truncate the output-sensitive spectrum, then map back.
        yd=y*scale
        G=yd.T@yd/len(x)
        G=.5*(G+G.roll((m,m),(0,1)))
        vals=[];vecs=[];signs=[]
        for parity in (1.,-1.):
            w,u=torch.linalg.eigh(G[:m,:m]+parity*G[:m,m:])
            vals.append(w);vecs.append(u);signs.append(torch.full_like(w,parity))
        v=torch.cat(vals).clamp_min(0)
        order=v.argsort(descending=True)[:min(256,len(v))]
        d=torch.cat(vecs,1)[:,order]/(2.**.5)
        z=torch.cat(signs)[order]
        A=torch.cat((d,d*z),0).T@(scale[:,None]*dw)
        diff=d/scale[:m,None]
        mag=diff.norm(dim=0).clamp_min(1e-9)*2.**.5
        diff=diff/mag
        A=A*mag[:,None]
        ip,si=sym[k]
        assert (A.cpu()-A.cpu()[:,ip]*si*z.cpu()[:,None]).abs().max()<1e-5
        sel=torch.arange(len(ip))<=ip
        energy=v[order].double().cpu()
        if mode=='spectral':energy/=v.sum().cpu().clamp_min(1e-20)
        parts[k]=(A.cpu()[:,sel],diff.T.cpu(),z.cpu().to(torch.int8),energy,db,sym[k],dw.size(1)+dw.size(0))
    return patch,parts

def shared_ranks(raw,mode):
    if not raw:return {}
    sizes={}
    for k,(A,B,_,_,_,_,mac) in raw[0][2].items():
        sizes[k]=(A.shape[1],B.shape[1],mac)
    def cost(k,n):
        left,right,_=sizes[k]
        return ((left*n+63)//64+(right*n+63)//64)*50+n
    def budget(r):
        return sum(cost(k,n) for k,n in r.items()),sum(n*sizes[k][2] for k,n in r.items())
    uniform={k:112 for k in sizes}
    if mode=='metric':return uniform
    cap,mac=budget(uniform)
    scores={k:sum(parts[k][3] for _,_,parts in raw) for k in sizes}
    ranks={k:32 for k in sizes}
    while True:
        pool={}
        for k,r in ranks.items():
            if r+16>len(scores[k]):continue
            b1,m1=budget({**ranks,k:r+16})
            if b1>cap or m1>mac:continue
            pool[k]=float(scores[k][r:r+16].sum())/(cost(k,r+16)-cost(k,r))
        if not pool:break
        ranks[max(pool,key=pool.get)]+=16
    return ranks

def finish(raw,ranks,t):
    bank=[];maps={}
    for i,patch,parts in raw:
        for k,(A,B,z,energy,db,sym,_) in parts.items():
            n=ranks[k]
            patch[k]=((fold.qput(A[:n].clone(),6),fold.qput(B[:n].clone(),6),z[:n].clone()),db)
            maps[k]=sym
        bank.append((dict(origin=i,targets=[i],summary=t-1),patch))
    return bank,maps

@torch.no_grad()
def run(order,mode):
    src=R/('cl'+str(order))
    out=D/f'order{order}'/mode
    assert mode in ('adaptive','spectral','metric')
    torch.backends.cuda.matmul.allow_tf32=False
    assert order in (38,53,63,101,48)
    assert not (out/'last.pt').exists()
    priority={}
    ledger=[]
    means=[];covs=[]
    if order in (101,48):gate_update(src,1,means,covs)
    for t in range(2,8):
        if t>2:
            priority[t-1]=strength(src,t-1,mode)
        keys=sorted(priority,key=lambda i:(priority[i]['priority'],i),reverse=True)[:3]
        route=[j if j in keys else 0 for j in range(1,t+1)]
        # General update needs only latest policy pair and prior retained patches.
        base=b.load(ck(src,t))
        assert Path(base['args']['resume']).resolve()==ck(src,t-1).resolve()
        gate=gate_update(src,t,means,covs) if order in (101,48) else b.gate_at(t)[0] if order==38 else s.update_gate(src/'state/memory',t,src/'tasks'/f'T{t}')
        raw=[]
        maps={}
        keep=sorted(set(route)-{0})
        last=b.load(out/'last.pt') if t>2 else None
        prev=last['meta']['origins'] if last else []
        if last:assert last['iteration']==(t-1)*500
        assert set(keep)<=set(prev)|{t-1}
        for i in keep:
            if i==t-1:
                old=b.load(ck(src,t-1))
            else:
                old=b.recover(dict(last,patches=[last['patches'][prev.index(i)]]),fold.unpack)
            patch,parts=components(base,old,st(src,t-1)/'mem/joint.npz',t,mode)
            raw.append((i,patch,parts))
            del old
        del last
        rank=shared_ranks(raw,mode)
        bank,maps=finish(raw,rank,t)
        info=dict(ranks=rank,previous=prev,compressed=keep,mode=mode,stage=t,priority=priority.copy(),route=route)
        for name,subset in [('compact',bank)]:
            z=s.pack(base,gate,subset,maps)
            z['meta'].update(origins=[w['origin'] for w in z['slots']],base_sha=b.sha(ck(src,t)),
                 src=b.sha(__file__),rank=rank,base_macs=sum(w.numel() for k,w in z['pi'].items() if k.endswith('.weight')),
                 order=order,rule=info.copy(),arm=name)
            assert z['meta']['patch_bytes']<=2503716
            z['args']=dict(z['args'],log_dir=str(out))
            folder=out
            s.write_model(folder,z)
            info[name]=dict(origins=z['meta']['origins'],bytes=(folder/'last.pt').stat().st_size,patch_bytes=z['meta']['patch_bytes'],
                sha256=b.sha(folder/'last.pt'))
        if ledger:
            assert set(info['compact']['origins']).issubset(set(ledger[-1]['compact']['origins'])|{t-1})
        ledger.append(info)
        (out/'ledger.json').write_text(json.dumps(ledger,indent=2))
        print(t,info,flush=True)
        del bank,base,z
    assert len(ledger[-1]['compact']['origins'])==3
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
