"""Execute a single seed/order in the school's two-GPU queue, one method at a time."""
import run,sys,os,argparse
from pathlib import Path
gpu,order,seed=sys.argv[1:4]
order,seed=int(order),int(seed)
a=argparse.Namespace(archive=run.ARCHIVE,out=run.ROOT/'results',gpu=gpu,no_graph=False,
                    humantracker=Path(os.environ['HUMANTRACKER_ROOT']) if 'HUMANTRACKER_ROOT' in os.environ else None)
cfg=run.read(run.ROOT/'tasks.json')
run.validate(cfg)
key=('joint' if order==0 else f'order{order}')+'/seed'+str(seed)
q=run.Queue(a,cfg)
with run.lock(a.out/'lanes'/key):
    for method in sys.argv[4:]:
        held=method.startswith('test-')
        method=method.removeprefix('test-')
        assert (order==0)==(method=='joint')
        q.evaluate(order or 38,seed,method,held)
