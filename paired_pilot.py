"""CL38/seed0 复核同权重主表，先跑 PGG、逐步调用和人工换用，再纳入完整统计。"""
import argparse
import run
a=argparse.Namespace(archive=run.ARCHIVE,out=run.ROOT/'results',gpu="0",no_graph=False,humantracker=None)
cfg=run.read(run.ROOT/'tasks.json')
with run.lock(a.out):
    q=run.Queue(a,cfg)
    for method in ['stay','always','hindsight']:
        q.evaluate(38,0,method,False)
    for action in ['extra','categories','priority']:
        q.report(action)
