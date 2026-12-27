"""CL76: always save one response-fold per boundary. Reuse identical CL38 training."""
from pathlib import Path
import sys, time, json, torch, os
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'cl47'),str(R/'cl38/jacobian_src/src')]
import stream47 as s
from stream47 import b,fold
assert s.P['rank']==192 and s.P['bits']==6
gold=R/'cl43/shared/fold_192_6/last.pt'
def ck(t):
    return s.stage_dir('original',t)/'last.pt'
def joint(t):
    return s.stats_path('original',t)
def compress(base,teacher,i,j):
    p,maps,err=s.compress(base,teacher,joint(j),j+1)
    assert all(0<=x<=1.1 for x in err)
    return (dict(origin=i,targets=[i],summary=j,rel_errors=err),p),maps
def commit(out,z,t,base,started,rows):
    z['meta']=dict(name=out.name,origins=[w['origin'] for w in z['slots']],
        base_macs=sum(w.numel() for k,w in z['pi'].items() if k.endswith('.weight')),
        base_sha=b.sha(ck(t)),src=b.sha(__file__),compressor=b.sha(s.__file__),
        recovery=b.sha(b.__file__),fold=b.sha(fold.__file__),rank=192,
        patch_bytes=fold.nbytes(z['patches'])+fold.nbytes(z['maps']),
        base_bytes=fold.nbytes(z['pi']),gate_bytes=fold.nbytes(z['gate']))
    z['args']=dict(base['args'],log_dir=str(out))
    assert z['iteration']==t*500 and z['meta']['origins']==list(range(1,t))
    s.write_model(out,z)
    ptr=out/'last.pt'
    row=dict(t=t,**z['meta'],sha256=b.sha(ptr),file_bytes=ptr.stat().st_size,
             elapsed=time.monotonic()-started,slots=z['slots'],gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    rows.append(row)
    (out/'ledger.json').write_text(json.dumps(rows,indent=2))
    print(t,out.name,row['origins'],row['patch_bytes'],row['file_bytes'],row['elapsed'],flush=True)
@torch.no_grad()
def build(kind):
    out=D/kind
    assert not (out/'last.pt').exists()
    rows=[]
    # Post-hoc upper reference with T4/T6 kept byte-for-byte from CL43.
    if kind=='direct':
        t0=time.monotonic()
        ref=b.load(gold)
        base=b.load(ck(7))
        assert ref['meta']['base_sha']==b.sha(ck(7))
        bank=[]
        for i in range(1,7):
            if i in (4,6):
                slot=dict(origin=i,targets=[i],summary=i,inherited=b.sha(gold))
                entry=(slot,ref['patches'][(6,4).index(i)])
            else:
                entry,maps=compress(base,b.load(ck(i)),i,i)
                for k in maps:
                    assert all(torch.equal(x,y) for x,y in zip(maps[k],ref['maps'][k]))
            bank.append(entry)
        z=s.pack(base,ref['gate'],bank,ref['maps'])
        assert all(torch.equal(w,ref['pi'][k]) for k,w in z['pi'].items())
        commit(out,z,7,base,t0,rows)
        return
    assert kind=='rolling'
    # Each boundary reads the latest training pair, one cumulative joint summary,
    # prior compressed bank and Gaussian moments. Old full teachers are never reloaded.
    for t in range(2,8):
        t0=time.monotonic()
        base=b.load(ck(t))
        assert Path(base['args']['resume']).resolve()==ck(t-1).resolve()
        gate,_=b.gate_at(t)
        bank=[]
        if t>2:
            assert b.sha(out/'last.pt')==rows[-1]['sha256']
            prev=b.load(out/'last.pt')
            assert prev['iteration']==500*(t-1)
            for i,p in enumerate(prev['patches'],1):
                approx=b.recover(dict(prev,patches=[p]),fold.unpack)
                entry,maps=compress(base,approx,i,t-1)
                bank.append(entry)
            del prev,approx,p
        entry,maps=compress(base,b.load(ck(t-1)),t-1,t-1)
        bank.append(entry)
        z=s.pack(base,gate,bank,maps)
        commit(out,z,t,base,t0,rows)
        del bank,z,base
if __name__=='__main__':
    build(sys.argv[1])
