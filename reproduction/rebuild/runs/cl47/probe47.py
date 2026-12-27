"""CL47 measured frozen prefix quantization and batch sensitivity. No training."""
from pathlib import Path
import hashlib,sys,time,os,json,shutil,tempfile,csv
import torch
from compact47 import pack_csvs,decode_npz
H=Path(__file__).resolve().parent
R=H.parent
C=R/'cl38'
sys.path.insert(0,str(C))
import score38 as ev
F=R/'cl46/prefix_probe_v2'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def store(p,x):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    temp.replace(p)
def make_archive(source,path,mode):
    if not path.exists():
        pack_csvs(sorted(source.glob('*.csv')),path,mode)
    return path
def expand(path,dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as t:
        d=decode_npz(path,t)
        for f in Path(t).glob('*.csv'):
            assert not (dest/f.name).exists()
            f.rename(dest/f.name)
        return [Path(z['name']).stem for z in d['files']]
def summary(score,groups):
    out={}
    for i,names in groups.items():
        a=[r for name in names for r in score['per_clip'][name]['replicas']]
        out[str(i)]=dict(p=sum(x['success'] for x in a),n=len(a),completion=sum(x['completion'] for x in a)/len(a),
                     native=sum(x['native_pass_same_rollout'] for x in a),nonfinite=sum(x['nonfinite'] for x in a))
    return out
def evaluate(folder,stage,data,groups,dest,simulate=ev.sc.simulate):
    expected={p.stem:digest(p) for p in data.glob('*.csv')}
    assert set(expected)=={x for names in groups.values() for x in names}
    def check(args,path,training):
        assert Path(path).resolve()==data.resolve()
        return expected
    ev.check_input=check
    ev.simulate=simulate
    scratch=dest.with_suffix('.scoring')
    sys.argv=['score38.py','--run_dir',str(folder),'--iteration',str(500*stage),'--reps','4',
              '--motion_dir',str(data),'--output',str(scratch)]
    torch.cuda.reset_peak_memory_stats()
    ev.main()
    d=read(scratch)
    d.update(groups=summary(d,groups),clip_hashes=expected,peak_allocated=torch.cuda.max_memory_allocated(),
             eval_wrapper_sha=digest(Path(__file__)),device_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
    store(dest,d);scratch.unlink()
    print('groups',d['groups'],flush=True)
    return d
def test(mode,stage,repeat):
    w=H/'probe'/mode;w.mkdir(exist_ok=True,parents=True)
    dest=w/f'T{stage}_r{repeat}.json'
    if dest.exists():return
    with tempfile.TemporaryDirectory(dir=w) as t:
        groups={};d=Path(t);start=time.monotonic();n=0
        for i in range(1,min(stage,6)+1):
            p=make_archive(F/f'T{i}/clips',w/f'T{i}.npz',mode)
            groups[i]=expand(p,d);n+=p.stat().st_size
        elapsed=time.monotonic()-start
        b=C/('common' if stage==1 else 'jacobian')/f'T{stage}'
        y=evaluate(b,stage,d,groups,dest)
        y.update(mode=mode,archive_bytes=n,preparation_seconds=elapsed)
        store(dest,y)
if __name__=='__main__':test(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
