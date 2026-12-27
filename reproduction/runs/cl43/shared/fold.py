"""Conditional left/right-equivariant low-rank factors, grouped symmetric packing."""
from shared import *
sys.path.insert(0,str(R/'cl39'))
from codec import pack

def qput(x,bits):
    return (list(x.shape),pack(x.contiguous(),bits))

def qget(pair,bits):
    shape,(b,scale)=pair
    q=np.unpackbits(b.numpy()).reshape(-1,bits)@(1<<np.arange(bits,dtype=np.uint8))
    a=(torch.from_numpy(q).view(-1,64).float()-((1<<(bits-1))-1))*scale.float()
    return a.flatten()[:np.prod(shape)].reshape(shape)

def factor(dw,g,rank,sym,bits):
    # In the reflection-even and -odd output spaces, diagonalize covariance
    # independently. Every retained direction has a definite parity.
    m=dw.size(0)//2
    g=.5*(g+g.roll((m,m),(0,1)))
    vals=[];vecs=[];par=[]
    for s in (1.,-1.):
        w,u=torch.linalg.eigh(g[:m,:m]+s*g[:m,m:])
        vals.append(w);vecs.append(u);par.append(torch.full_like(w,s))
    ids=torch.cat(vals).argsort(descending=True)[:rank]
    d=torch.cat(vecs,1)[:,ids]/(2.**.5)
    s=torch.cat(par)[ids]
    v=torch.cat((d,d*s),0)
    a=(v.T@dw)
    ip,si=sym
    idx=torch.arange(len(ip))<=ip
    assert (a.cpu()-a.cpu()[:,ip]*si*s.cpu()[:,None]).abs().max()<1e-5
    return (qput(a.cpu()[:,idx],bits),qput(d.T.cpu(),bits),s.cpu().to(torch.int8))

def unpack(p,sym,bits):
    pa,pd,s=p
    a=qget(pa,bits);d=qget(pd,bits).T
    ip,si=sym;idx=(torch.arange(len(ip))<=ip)
    z=a.new_zeros(len(s),len(ip))
    z[:,idx]=a
    z[:,~idx]=z[:,ip[~idx]]*si[~idx]*s[:,None]
    return z,torch.cat((d,d*s),0)

def buildfold(name):
    t0=time.monotonic()
    kind,rank,bits=name.split('_');rank=int(rank);bits=int(bits)
    assert kind=='fold' and bits in (4,6,8)
    basis=load(C/'jacobian/T7/last.pt')
    source=R/'cl39/mixlast/last.pt'
    mix=load(source)
    store=load(R/'cl40/bank_mixlast/last.pt')
    assert store['prev']==sha(source)
    assert mix['meta']['base']==sha(C/'jacobian/T7/last.pt')
    st=dict(ids=mix['gate39']['ids'],stats=store['stats'])
    trunk={k:v.bfloat16() if k.startswith(('enc.','dec.')) else v for k,v in basis['pi'].items()}
    patches=[];diag=[];maps={}
    nn=0
    for t in (6,4):
        old=load(C/f'jacobian/T{t}/last.pt')
        p={k:v for k,v in old['pi'].items() if '_norm.' in k and not k.endswith('count')}
        for key,x in teachers(t,old):
            w=key+'.weight';b=key+'.bias'
            dw=old['pi'][w].cuda()-basis['pi'][w].cuda()
            db=old['pi'][b].cuda()-basis['pi'][b].cuda()
            y=F.linear(x,dw)
            if dw.size(0)<=32:
                p[key]=(dw.cpu().half(),db.cpu().half())
                fraction=1.;nn+=dw.numel()
            else:
                i=mix['old39'][w]
                maps[key]=(i['i'],i['si'])
                q=factor(dw,y.T@y,rank,maps[key],bits)
                p[key]=(q,db.cpu().half())
                a,d=unpack(q,maps[key],bits)
                nn+=a.numel()+d.numel()
                yp=F.linear(F.linear(x,a.cuda()),d.cuda())
                fraction=float(1-(y-yp).square().sum()/y.square().sum())
            diag.append(dict(t=t,layer=key,fraction=fraction))
        patches.append(p)
    nbase=sum(v.numel() for k,v in trunk.items() if k.endswith('.weight'))
    meta=dict(name=name,base_bytes=nbytes(trunk),patch_bytes=nbytes(patches)+nbytes(maps),gate_bytes=nbytes(st),base_macs=nbase,batch_patch_macs=nn,
              diag=diag,elapsed_s=time.monotonic()-t0,src=sha(__file__),trunk_src=sha(H/'shared.py'),base_sha=sha(C/'jacobian/T7/last.pt'))
    out=H/name;out.mkdir(exist_ok=True)
    args=dict(basis['args'],log_dir=str(out))
    with (out/'last.pt').open('xb') as f:torch.save(dict(pi=trunk,iteration=3500,args=args,patches=patches,gate=st,maps=maps,bits=bits,meta=meta),f)
    meta['bytes']=(out/'last.pt').stat().st_size
    (out/'meta.json').write_text(json.dumps(meta,indent=2))
    print(name,meta['bytes'],nn,meta['elapsed_s'])

def restore(z):
    for p in z['patches']:
        for k in p:
            if '_norm.' in k:continue
            q,b=p[k]
            if k in z['maps']:
                a,d=unpack(q,z['maps'][k],z['bits'])
                p[k]=(a,d,b)
            else:p[k]=(q,None,b)
    return z

def score():
    import score38 as ev
    dest=Path(sys.argv[sys.argv.index('--output')+1])
    z=restore(load(dest.parent/'last.pt'))
    def simulate(env,m,pi,k,hist,refs,graph):
        s=Shared(pi,z,len(refs))
        return ev.sc.simulate(env,m,s,k,hist,refs,graph)
    ev.simulate=simulate
    ev.main()
    d=json.loads(dest.read_text())
    d['adapter43']=dict(meta=z['meta'],score_source=sha(__file__))
    dest.write_text(json.dumps(d,indent=2))
if __name__=='__main__':
    with torch.no_grad():
        if sys.argv[1]=='build':buildfold(sys.argv[2])
        else:score()
