"""Risk-ranked continuous-prefix sentinels for online correction triggers.

At an old-task boundary this script rolls out the old policy, selects the
highest closed-loop risk point in each mastered clip, and stores the reference
prefix from clip start through five seconds after that point. Later policies
are evaluated on the same prefixes from the true clip start, preserving
accumulated closed-loop error.
"""
from pathlib import Path
import sys, csv, json, math, hashlib, time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
C=RUNS/'cl38'
sys.path.insert(0,str(C))
import score38 as ev
from blinkmimic import networks

REPS=4
HORIZON=250   # five seconds at the 50 Hz controller rate
MIN_PREFIX_FRAC=.35

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def checkpoint(stage):
    bank='common' if int(stage)==1 else 'jacobian'
    return C/bank/f'T{int(stage)}'/'last.pt'

def make_policy(ck,robot,motion,kin,device):
    a=ck['args']
    networks.AMP_DTYPE=torch.bfloat16 if a.get('amp')=='bf16' else None
    mdp=ev.MDP(kin,motion,torch.tensor(robot.default_joint_pos_list(),device=device),
              ev.XiLayout(robot,device).dim,robot.sensing)
    def widths(key):
        return tuple(int(x) for x in a.get(key,'2048,1024,512,256').split(','))
    pi=networks.Policy(mdp.obs_dim,motion.goal_dim(a['goal_frames']),robot.num_joints,
                       hist=a['hist'],enc_hidden=widths('enc_hidden'),dec_hidden=widths('dec_hidden'),
                       **networks.policy_kwargs(a,robot)).to(device).eval()
    pi.load_state_dict(ck['pi'],strict=True)
    return pi,mdp

def risk_series(states,refs,motion,kin):
    for name in ('axes','off_p','off_R'):
        setattr(kin,name,getattr(kin,name).double())
    starts=motion.clip_start[refs]
    lengths=motion.clip_len[refs]
    h0,R0=ev.sc.errors(motion,kin,states[0],starts)
    inv_R0=torch.linalg.inv(R0)
    inv_p0=-(inv_R0@h0.unsqueeze(-1))
    mask=torch.arange(len(states),device=refs.device)[:,None] < lengths
    t,world=torch.where(mask)
    indices=ev.sc.ht.WHOLE_BODY_HEIGHT_INDICES.tolist()
    risk=torch.full(states.shape[:2],torch.inf,dtype=torch.float64,device=refs.device)
    for ts,ws in zip(t.split(32768),world.split(32768)):
        batch=states[ts,ws]
        p,R=ev.sc.errors(motion,kin,batch,starts[ws]+ts)
        dz=(p[:,:,2]+(R[:,:,2:3]@inv_p0[ws]).flatten(1))[:,indices]
        pelvis=R[:,0]@inv_R0[ws,0]
        angle=torch.acos(((pelvis.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1))
        margin=torch.maximum(dz.abs().amax(-1)/.25,angle)
        risk[ts,ws]=torch.where(torch.isfinite(batch).all(1)&torch.isfinite(margin),margin,torch.inf)
    return risk.cpu().numpy()

@torch.no_grad()
def build(stage):
    stage=int(stage)
    if stage not in range(1,7):raise ValueError('build supports T1 through T6')
    out=ROOT/'prefix_probe_v2'/f'T{stage}'
    if out.exists():
        manifest_path=out/'manifest.json'
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            assert all((out/'clips'/r['prefix_file']).exists() for r in manifest['files'] if r.get('selected'))
            print('REUSE_EXISTING_MANIFEST',str(manifest_path),flush=True)
            return
        raise FileExistsError(out)
    task=C/'tasks'/f'T{stage}'
    ck_path=checkpoint(stage)
    ck=torch.load(ck_path,map_location='cpu',weights_only=False)
    device='cuda:0';robot=ev.get_robot('g1');kin=ev.Kinematics(robot,device)
    motion=ev.MotionLib.from_dir(str(task),robot,kin,device)
    pi,mdp=make_policy(ck,robot,motion,kin,device)
    count=len(motion.names)
    refs=torch.arange(count,device=device).repeat(REPS)
    env=ev.TrackingSim(ev.make_sim(robot),len(refs),robot,motion,mdp,device,
                       eval_mode=True,randomize=False)
    states,_=ev.simulate(env,motion,pi,ck['args']['goal_frames'],ck['args']['hist'],refs,True)
    risk=risk_series(states,refs,motion,kin)
    dest=out/'clips';dest.mkdir(parents=True)
    source_dir=task
    rows=[]
    for j,name in enumerate(motion.names):
        cols=j+np.arange(REPS)*count
        clip_len=int(motion.clip_len[j])
        per=risk[:clip_len,cols]
        good=np.isfinite(per).all(0)&(per.max(0)<1.0)
        if int(good.sum())<2:
            rows.append(dict(clip=name,selected=False,reason='fewer than two passing old-policy replicas',
                             baseline_passing_replicas=int(good.sum())))
            continue
        med=np.median(per[:,good],axis=1)
        limit=clip_len-HORIZON-1
        if limit<=10:raise RuntimeError((name,limit))
        k=int(np.argmax(med[10:limit+1])+10)
        peak=float(med[k])
        prefix50=min(clip_len,max(math.ceil(clip_len*MIN_PREFIX_FRAC),k+HORIZON+1))
        src_path=source_dir/f'{name}.csv'
        raw=src_path.read_text(encoding='utf-8-sig').splitlines()
        _,_,_,source_hz=robot.load_motion(str(src_path))
        # Match MotionLib's source-to-controller resampling exactly.
        src_len=min(len(raw),max(2,math.ceil((prefix50-1)*source_hz/50)+1))
        actual50=math.floor((src_len-1)*50/source_hz+1e-9)+1
        if actual50<prefix50:
            src_len=min(len(raw),src_len+1)
            actual50=math.floor((src_len-1)*50/source_hz+1e-9)+1
        target=dest/f'{name}.csv'
        target.write_text('\n'.join(raw[:src_len])+'\n',encoding='utf-8')
        rows.append(dict(clip=name,selected=True,baseline_passing_replicas=int(good.sum()),
                         old_policy_max_risk=peak,risk_frame_50hz=k,
                         prefix_frames_50hz=int(actual50),prefix_seconds=actual50/50,
                         source_frames=src_len,source_hz=source_hz,source_sha256=sha(src_path),
                         prefix_file=target.name,prefix_bytes=target.stat().st_size))
    selected=[r for r in rows if r.get('selected')]
    if not selected:raise RuntimeError('no passing old-policy sentinel clips')
    manifest=dict(stage=stage,policy_checkpoint=str(ck_path),checkpoint_sha256=sha(ck_path),
                  selection='one peak of maximum normalized closed-loop tracking risk per old-policy clip; '
                            'only clips with at least two fully passing old-policy replicas',
                  risk='max(whole-body local height deviation / 0.25 m, pelvis angle / 1 rad)',
                  post_peak_horizon_frames=HORIZON,min_prefix_fraction=MIN_PREFIX_FRAC,
                  reps=REPS,controller_hz=50,
                  selected_clips=len(selected),prefix_reference_payload_bytes=sum(r['prefix_bytes'] for r in selected),
                  files=rows)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (out/'windows.csv').open('w',newline='',encoding='utf-8') as f:
        fields=list(dict.fromkeys(key for row in rows for key in row))
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2),flush=True)
    print('SELECTED',json.dumps(selected,indent=2),flush=True)

@torch.no_grad()
def score(stage,model_stage):
    stage=int(stage);model_stage=int(model_stage)
    source=ROOT/'prefix_probe_v2'/f'T{stage}'
    out=ROOT/'prefix_probe_v2_scores'/f'T{stage}'
    out.mkdir(parents=True,exist_ok=True)
    dest=out/f'model_T{model_stage}.json'
    if dest.exists():raise FileExistsError(dest)
    prefix=source/'clips'
    expected={p.stem:sha(p) for p in prefix.glob('*.csv')}
    assert expected
    def allow_posthoc(args,folder,train_folder):
        assert Path(folder).resolve()==prefix.resolve()
        actual={p.stem:sha(p) for p in prefix.glob('*.csv')}
        assert actual==expected
        return expected
    ev.check_input=allow_posthoc
    model=checkpoint(model_stage)
    sys.argv=['score38.py','--run_dir',str(model.parent),'--iteration',str(model_stage*500),
              '--reps',str(REPS),'--motion_dir',str(prefix),'--output',str(dest)]
    ev.main()
    d=json.loads(dest.read_text())
    manifest=json.loads((source/'manifest.json').read_text())
    d['prefix_sentinel']=dict(task_stage=stage,model_stage=model_stage,
                              manifest_sha256=sha(source/'manifest.json'),
                              checkpoint_sha256=sha(model),
                              reference_payload_bytes=manifest['prefix_reference_payload_bytes'])
    dest.write_text(json.dumps(d,indent=2)+'\n')

if __name__=='__main__':
    if sys.argv[1]=='build':build(int(sys.argv[2]))
    elif sys.argv[1]=='score':score(int(sys.argv[2]),int(sys.argv[3]))
    else:raise ValueError(sys.argv)
