from pathlib import Path
import csv,hashlib,json,io
D=Path(__file__).resolve().parent
R=D.parent
C=R/'cl38'
order=(1,2,4,3,5,6,7)
counts=(12,4,3,2,8,5,6)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ensure(p,content):
    p.parent.mkdir(parents=True,exist_ok=True)
    assert not p.is_symlink() and p.resolve().is_relative_to(D)
    if p.exists():assert p.read_bytes()==content,p
    else:p.write_bytes(content)
def link(p,src):
    assert src.is_dir()
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.is_symlink():p.symlink_to(src.resolve(),target_is_directory=True)
    assert p.resolve()==src.resolve()
def create(src,path,edits):
    buf=src.read_text()
    for before,after in edits:
        assert buf.count(before)==1,(src,before)
        buf=buf.replace(before,after)
    compile(buf,str(path),'exec')
    ensure(path,buf.encode('utf8'))
    return sha(path)
assert sha(C/'manifest.csv')=='677bb4d5ec45cd073e49526a7ca0703a61ed06f99f3d2adff2ada336aefe4c7d'
src=list(csv.DictReader((C/'manifest.csv').open()))
rows=[]
for stage,i in enumerate(order,1):
    group=[dict(r,task=f'T{stage}') for r in src if r['task']==f'T{i}']
    assert len(group)==counts[stage-1]
    rows+=group
    link(D/f'tasks/T{stage}',C/f'tasks/T{i}')
assert len({r['clip'] for r in rows})==40
buf=io.StringIO()
w=csv.DictWriter(buf,fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
ensure(D/'manifest.csv',buf.getvalue().encode())
ensure(D/'all_dir',(C/'all_dir').read_bytes())
for side in ['common/T1','jacobian/T2','jacobian_src/data']:link(D/side,C/side)
sources={}
for f in sorted((C/'jacobian_src/src/blinkmimic').rglob('*.py')):
    edits=[('(12,4,2,3,8,5,6)[start//500]','(12,4,3,2,8,5,6)[start//500]')] if f.name=='protect34.py' else []
    sources[str(f.relative_to(C))]=create(f,D/f.relative_to(C),edits)
common=[('(12, 4, 2, 3, 8, 5, 6)',str(counts))]
sources['score_stage.py']=create(C/'score38.py',D/'score_stage.py',common+[('import memory38','import memory101 as memory38')])
sources['memory101.py']=create(C/'memory38.py',D/'memory101.py',common+[("'sprint', 'jumps'","'jumps', 'sprint'")])
ensure(D/'protocol.json',(json.dumps(dict(start=sha(D/'jacobian/T2/last.pt'),order=order,counts=counts,manifest=sha(D/'manifest.csv'),sources=sources,
                    plan=sha(D/'PLAN.md'),script=sha(D/'run101.sh'),seed=0,iterations=3500),indent=2)+'\n').encode())
print('CL101 prepared',order,counts)
