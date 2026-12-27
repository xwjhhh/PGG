"""Bounded historical correction bank. T(i) receives only current data, previous
Jacobian policy/statistics, previous deployment and the explicitly retained probe memory.
Full old trajectories may be evaluated only after a decision file is sealed.
"""
from pathlib import Path
from statistics import median
import csv,sys,time,json,copy,tempfile,os,shutil,math
import numpy as np
import torch
import torch.nn.functional as F
D=Path(__file__).resolve().parent
R=D.parent
C=R/'cl38'
sys.path[:0]=[str(C/'jacobian_src/src'),str(R/'cl46'),str(R/'cl43/shared'),str(R/'cl43/impact')]
import probe47 as pr
from probe47 import digest,read,store,ev
import boundary_patch46 as b
import continuous_prefix46 as pf
import fold
from sparse43 import Routed
from blinkmimic.networks import Policy,policy_kwargs
from blinkmimic.robot import get_robot
P=read(D/'protocol.json')
def stage_dir(domain,t):
    src=R/'cl48' if domain=='swap' and t>=6 else C
    return src / ('common' if t==1 else 'jacobian') / f'T{t}'
def datadir(domain,t):
    return (R/'cl48' if domain=='swap' else C)/'tasks'/f'T{t}'
def write_model(dest,ck):
    dest.mkdir(parents=True,exist_ok=True)
    tmp=dest/'last.pt.tmp'
    torch.save(ck,tmp)
    tmp.replace(dest/'last.pt')
def med(reports):
    return {int(i):median(x['groups'][i]['p'] for x in reports) for i in reports[0]['groups']}
def stats_path(domain,t):return stage_dir(domain,t)/'mem/joint.npz'
def prefix(domain,t,folder):
    # Each archive can be created only at its own acquisition stage.
    p=folder/f'T{t}.npz'
    if not p.exists():
        if domain=='swap' and t==6:
            # Risk selection reads only the new T6. Use CL46 routines unchanged.
            pf.ROOT=folder
            pf.C=R/'cl48'
            pf.checkpoint=lambda i:stage_dir(domain,i)/'last.pt'
            pf.build(t)
            src=folder/f'prefix_probe_v2/T{t}/clips'
        else:src=pr.F/f'T{t}/clips'
        pr.make_archive(src,p,'int16')
    return p
def update_gate(folder,t,data):
    """Cache 146-D current-class Gaussian moments, never all 1720-D matrices."""
    dest=folder/f'gate{t}.npz'
    ids=torch.cat((torch.arange(73),torch.arange(657,730)))
    if not dest.exists():
        robot=get_robot('g1')
        m=ev.MotionLib.from_dir(str(data),robot,ev.Kinematics(robot,'cpu'),'cpu')
        idx=torch.cat([torch.arange(s,s+n,5) for s,n in zip(m.clip_start.tolist(),m.clip_len.tolist())])
        u=torch.cat([m.goal(f,10)[:,ids] for f in idx.split(2048)]).double()
        a=u.mean(0);y=u-a
        np.savez(dest,mean=a.numpy(),cov=(y.T@y/len(y)).numpy())
    means=[];covs=[]
    for i in range(1,t+1):
        with np.load(folder/f'gate{i}.npz') as f:
            means.append(torch.tensor(f['mean']));covs.append(torch.tensor(f['cov']))
    return dict(ids=ids,stats=b.qda_stats(means,covs))
def teacher_inputs(old,p,seed):
    pi=Policy(99,730,29,**policy_kwargs(old['args'],get_robot('g1')))
    pi.load_state_dict(old['pi']);pi.cuda().eval()
    assert read(p.with_suffix('.json'))['sha256']==digest(p)
    with np.load(p) as z:
        x=(torch.from_numpy(z['mu'])+torch.randn(8192,256,generator=torch.Generator().manual_seed(seed))@torch.from_numpy(z['factor'])).cuda()
    o=pi.obs_norm(x[:,:990].reshape(-1,10,99)).flatten(1);h=pi.goal_norm(x[:,990:])
    for side in ('enc','dec'):
        if side=='dec':h=torch.cat((torch.tanh(h),o),dim=1)
        for j,layer in enumerate(getattr(pi,side)):
            if j%2==0:yield f'{side}.{j}',h
            h=layer(h)
def compress(base,old,joint,stage):
    sym=b.symmetries(base['args'])
    maps={};patch={k:v for k,v in old['pi'].items() if '_norm.' in k and not k.endswith('count')}
    diag=[]
    for k,x in teacher_inputs(old,joint,43000+stage-1):
        w=k+'.weight';bias=k+'.bias'
        dw=(old['pi'][w]-base['pi'][w]).cuda()
        db=old['pi'][bias]-base['pi'][bias]
        if dw.size(0)<=32:q=dw.cpu().half()
        else:
            maps[k]=sym[k]
            y=F.linear(x,dw)
            q=fold.factor(dw,y.T@y,P['rank'],maps[k],P['bits'])
            a,d=fold.unpack(q,maps[k],P['bits'])
            err=F.linear(F.linear(x,a.cuda()),d.cuda())-y
            diag.append(float(err.square().sum()/y.square().sum().clamp_min(1e-12)))
        patch[k]=(q,db.half())
    return patch,maps,diag

class Context(Routed):
    """Same two-slot graph for matched on/off tests. Single-slot files stay compact."""
    def __init__(self,pi,z,n,active):
        z=copy.deepcopy(z)
        count=len(z['patches'])
        if count==1:z['patches']*=2
        assert len(z['patches'])==2
        super().__init__(pi,z,n)
        self.e=torch.zeros(len(self.stats['m']),n,device='cuda')
        mapping=[0]*len(self.e)
        for j,entry in enumerate(z['slots'],1):
            for t in entry['targets']:
                assert not mapping[t-1] and t<len(mapping)
                mapping[t-1]=j if active else 0
        self.lookup=torch.tensor(mapping,device='cuda',dtype=torch.long)
    def __call__(self,h,g):
        q=g.index_select(1,self.ids)
        s=self.stats;u=q[None]-s['m'][:,None]
        t=(((u@s['P'])*u).sum(-1)+s['ld'][:,None])/(2*q.size(1))
        gap=(t-t.amin(0)).clamp(max=1.)
        self.e.mul_(.996).add_(gap)
        idx=self.lookup[self.e.argmin(0)]
        gate=torch.stack([idx==1,idx==2],1).bfloat16()
        def norm(x,key):
            m,v=self.norm[key];shift=m[idx];scale=(v[idx]+1e-4).sqrt()
            if x.ndim==3:shift,scale=shift[:,None],scale[:,None]
            return (x-shift)/scale
        z=self.run(norm(g,'goal_norm'),'enc',gate).tanh()
        o=norm(h,'obs_norm').flatten(1)
        a=self.run(torch.cat((z,o),1),'dec',gate)
        pi=self.pi
        return a+(g[:,pi.ref_off:pi.ref_off+29]-pi.ref_q0)/pi.ref_alpha

def run_model(folder,t,data,groups,dest,enabled=True):
    if dest.exists():
        a=read(dest);assert a['weights_sha256']==digest(folder/'last.pt') and a['enabled']==enabled
        assert a['clip_hashes']=={p.stem:digest(p) for p in data.glob('*.csv')}
        return a
    z=fold.restore(b.load(folder/'last.pt'));meta={}
    def sim(env,m,pi,k,hist,refs,graph):
        if not z['slots']:return ev.sc.simulate(env,m,pi,k,hist,refs,graph)
        runner=Context(pi,z,len(refs),enabled)
        out=ev.sc.simulate(env,m,runner,k,hist,refs,graph)
        counts=runner.counts.tolist()
        assert sum(counts)==(int(m.clip_len.max())-1)*len(refs)
        meta.update(counts=counts,padded=runner.padded.item(),
                    useful_mac_share=.35163*sum(counts[1:])/sum(counts),
                    padded_mac_share=.35163*runner.padded.item()/sum(counts))
        return out
    a=pr.evaluate(folder,t,data,groups,dest,sim)
    a.update(enabled=enabled,route=meta,stream_source=digest(Path(__file__)))
    store(dest,a)
    return a

def decision(start,n,base,cand,targets,t):
    reasons=[];gain={i:cand[i]-base[i] for i in range(1,t+1)}
    for i in targets:
        if gain[i]<max(P['min_lost'],P['min_recovery_fraction']*(start[i]-base[i])):
            reasons.append('insufficient recovery T'+str(i))
    other=[i for i in range(1,t) if i not in targets]
    if any(gain[i]<-1 for i in other) or sum(gain[i] for i in other)<0:reasons.append('other old regression')
    if gain[t]<0:reasons.append('current regression')
    if sum(gain.values())<=0:reasons.append('no net gain')
    return dict(reasons=reasons,pass_gain=gain,targets=sorted(targets),total_gain=sum(gain.values()))
def trigger(start,base,n):
    return sorted(i for i in start if start[i]-base[i]>=max(P['min_lost'],P['min_drop_fraction']*n[i]))
def groups_work(t,domain,mem,data):
    groups={}
    for i in range(1,t):
        groups[i]=pr.expand(mem/f'T{i}.npz',data)
    groups[t]=[]
    for x in sorted(datadir(domain,t).glob('*.csv')):
        (data/x.name).symlink_to(x.resolve())
        groups[t].append(x.stem)
    return groups

def pack(base,gate,bank,maps):
    z=dict(pi={k:v.bfloat16() if k.startswith(('enc.','dec.')) else v for k,v in base['pi'].items()},
           args=base['args'],iteration=base['iteration'],gate=gate,maps=maps if bank else {},bits=P['bits'],
           patches=[x[1] for x in bank],slots=[x[0] for x in bank])
    z['meta']=dict(base_bytes=fold.nbytes(z['pi']),patch_bytes=fold.nbytes(z['patches'])+fold.nbytes(z['maps']),
                   gate_bytes=fold.nbytes(z['gate']),protocol=digest(D/'protocol.json'),source=digest(Path(__file__)))
    return z

def initial(domain,folder):
    # The first five checkpoints are identical across orders. Their probes are cached.
    folder.mkdir(exist_ok=True,parents=True)
    mem=folder/'memory';mem.mkdir(exist_ok=True)
    start={};n={};earlier=[]
    for t in range(1,6):
        p=prefix(domain,t,mem)
        data=datadir(domain,t)
        update_gate(mem,t,data)
        n[t]=4*len(list(data.glob('*.csv')))
        cached=[read(D/f'probe/int16/T{t}_r{r}.json') for r in (1,2)]
        assert all(a['weights_sha256']==digest(stage_dir(domain,t)/'last.pt') for a in cached)
        assert digest(p)==digest(D/f'probe/int16/T{t}.npz')
        m=med(cached);fire=trigger(start,m,n)
        earlier.append(dict(boundary=t,alerts=fire,median=m))
        if fire:raise RuntimeError(('need earlier candidate before T6',t,fire))
        start[t]=m[t]
    store(folder/'T5.json',dict(start=start,n=n,earlier=earlier,active=[],protocol=digest(D/'protocol.json')))

@torch.no_grad()
def step(domain,t,folder):
    t0=time.monotonic()
    mem=folder/'memory'
    if t==6 and not (folder/'T5.json').exists():initial(domain,folder)
    seal=folder/f'T{t}.json'
    if seal.exists():
        assert read(seal)['model_sha']==digest(folder/f'T{t}/last.pt')
        return
    prior=read(folder/f'T{t-1}.json')
    assert prior['protocol']==digest(D/'protocol.json')
    start={int(k):v for k,v in prior['start'].items()}
    n={int(k):v for k,v in prior['n'].items()}
    out=folder/f'T{t}';out.mkdir(parents=True,exist_ok=True)
    now=stage_dir(domain,t);old=stage_dir(domain,t-1)
    gate=update_gate(mem,t,datadir(domain,t))
    base=b.load(now/'last.pt')
    assert base['iteration']==t*500
    checks=dict(current=digest(now/'last.pt'),previous=digest(old/'last.pt'),joint=digest(stats_path(domain,t-1)))
    if t<7:
        archive=prefix(domain,t,mem)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            groups={i:pr.expand(mem/f'T{i}.npz',Path(tmp)) for i in range(1,t+1)}
            result=[]
            for j in (1,2):
                p=out/f'acquire_{j}.json'
                result.append(read(p) if p.exists() else pr.evaluate(now,t,Path(tmp),groups,p))
            acquired=med(result)[t]
    with tempfile.TemporaryDirectory(dir=out) as tmp, tempfile.TemporaryDirectory(dir=out) as scratch:
        data=Path(tmp); groups=groups_work(t,domain,mem,data)
        n[t]=4*len(groups[t])
        # Screen on deployed BF16 trunk, before selecting any teacher for compression.
        bare=pack(base,gate,[],{})
        path=Path(scratch)
        write_model(path,bare)
        screen=[run_model(path,t,data,groups,out/f'screen_{j}.json',False) for j in (1,2)]
        off=med(screen)
        fire=trigger(start,off,n)
        print('SCREEN',start,off,n,fire,flush=True)
        candidates=[];taken=set();maps={}
        begin=time.monotonic()
        if prior['active']:
            stored=folder/f'T{t-1}/last.pt'
            assert digest(stored)==prior['model_sha']
            prev=b.load(stored)
            for s,entry in enumerate(prev['slots']):
                targets=sorted(set(entry['targets']).intersection(fire))
                if not targets:continue
                view=dict(prev,patches=[prev['patches'][s]])
                teacher=b.recover(view,fold.unpack)
                patch,maps,diag=compress(base,teacher,stats_path(domain,t-1),t)
                candidates.append((dict(origin=entry['origin'],kind='rebased',targets=targets,rel_errors=diag),patch))
                taken.update(targets)
        new=sorted(set(fire)-taken)
        if new:
            # Previous checkpoint is the only full policy accessed besides current.
            teacher=b.load(old/'last.pt')
            assert teacher['iteration']==(t-1)*500
            patch,maps,diag=compress(base,teacher,stats_path(domain,t-1),t)
            candidates.append((dict(origin=t-1,kind='fresh',targets=new,rel_errors=diag),patch))
        def priority(a):
            return sum(start[i]-off[i] for i in a[0]['targets'])/fold.nbytes(a[1])
        candidates.sort(key=priority,reverse=True)
        build_s=time.monotonic()-begin
        attempts=[];chosen=bare
        bank=candidates[:P['max_slots']]
        while bank:
            ck=pack(base,gate,bank,maps)
            write_model(path,ck)
            # Identical low-rank execution code and checkpoint for on and forced-off arms.
            reps={False:[],True:[]}
            for j in (1,2):
                for active in ((False,True) if j==1 else (True,False)):
                    dest=out/f'bank{len(bank)}_{"on" if active else "off"}_{j}.json'
                    reps[active].append(run_model(path,t,data,groups,dest,active))
            targets={i for item,p in bank for i in item['targets']}
            no=med(reps[False]);yes=med(reps[True])
            audit=decision(start,n,no,yes,targets,t)
            if any(x['nonfinite'] for k in reps for x in reps[k]):audit['reasons'].append('nonfinite')
            audit.update(off=no,on=yes,slots=ck['slots'],patch_bytes=ck['meta']['patch_bytes'])
            attempts.append(audit)
            print('VERDICT',audit,flush=True)
            if not audit['reasons']:
                chosen=ck
                break
            bank=bank[:-1]
        write_model(out,chosen)
        if t<7:start[t]=acquired
        report=dict(domain=domain,t=t,start=start,n=n,screen=off,alerts=fire,attempts=attempts,active=chosen['slots'],
                    model_sha=digest(out/'last.pt'),model_bytes=(out/'last.pt').stat().st_size,meta=chosen['meta'],
                    checks=checks,protocol=digest(D/'protocol.json'),source=digest(Path(__file__)),
                    memory_bytes=sum(p.stat().st_size for p in mem.glob('*.npz')),
                    probe_bytes=sum(p.stat().st_size for p in mem.glob('T*.npz')),
                    training_shared_joint_bytes=stats_path(domain,t-1).stat().st_size,
                    build_s=build_s,total_s=time.monotonic()-t0)
        store(seal,report)
        print('LOCK',digest(seal),report['active'],flush=True)

def audit(domain,folder):
    locked=folder/'T7.json';record=read(locked)
    assert record['model_sha']==digest(folder/'T7/last.pt')
    groups={}
    source=R/'cl48' if domain=='swap' else C
    data=Path((C/'all_dir').read_text().strip())
    with (source/'manifest.csv').open() as f:
        for r in csv.DictReader(f):
            assert digest(data/(r['clip']+'.csv'))==r['sha256']
            groups.setdefault(int(r['task'][1:]),[]).append(r['clip'])
    for j in (1,2):
        for enabled in ((True,False) if j==1 else (False,True)):
            dest=folder/f'final_{"on" if enabled else "off"}_r{j}.json'
            a=run_model(folder/'T7',7,data,groups,dest,enabled)
            a['seal_sha']=digest(locked);store(dest,a)
if __name__=='__main__':
    domain,task=sys.argv[1:3]
    assert domain in ('original','swap')
    folder=D/'stream'/domain
    if task=='audit':audit(domain,folder)
    elif task=='initial':initial(domain,folder)
    else:
        assert int(task) in (6,7)
        step(domain,int(task),folder)
