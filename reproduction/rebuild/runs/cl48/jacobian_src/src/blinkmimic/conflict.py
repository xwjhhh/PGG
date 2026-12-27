"""Log task gradients in the feasible weight space and actual descent after optimizer and tying."""
import os,json,csv
from pathlib import Path
import torch
def dot(a,b):
    return torch.dot(a[0].reshape(-1),b[0].reshape(-1))+torch.dot(a[1],b[1])
def project(pair,perms):
    i,si,j,sj=perms
    w,b=pair
    return ((w+w.index_select(0,j).index_select(1,i)*si*sj[:,None])*.5,(b+b[j]*sj)*.5)

def adjust(d,n,o,mode):
    return d

class Control:
    def __init__(self,pi,tie,d,start):
        self.params=tuple(pi.parameters())
        self.groups=[((m.weight,m.bias),t) for m,*t in tie.layers]
        self.names=[('enc' if k<5 else 'dec')+str(1+k%5) for k in range(10)]
        assert [id(p) for p in self.params]==[id(p) for m,_ in self.groups for p in m]
        self.d=Path(d)
        self.mode=os.environ['CONTROL35']
        self.start=start
        self.written=0
        self.fields='nn oo no weight dd nd od final_dd final_nd final_od change_sq'.split()
        self.buf=torch.zeros(50,10,len(self.fields),device=self.params[0].device)
        self.index=torch.zeros((1,),device=self.params[0].device,dtype=torch.long)
        self.row=(self.d/'steps.csv').open('w',newline='')
        self.csv=csv.writer(self.row)
        self.csv.writerow(['iteration','layer']+self.fields)
        self.meta=dict(mode=self.mode,base_weight=.5,moments=os.environ['MOMENTS35'],start=start,
            convention='n = projected new gradient, o = projected .5 times memory gradient, d = params_before - params_after_optimizer_and_tying')
        (self.d/'rule.json').write_text(json.dumps(self.meta,indent=2))
    @torch.no_grad()
    def before(self,grads):
        self.saved=[]
        for k,(params,perms) in enumerate(self.groups):
            raw=tuple(p.grad for p in params)
            aux=grads[2*k:2*k+2]
            n=project(raw,perms)
            o=project(aux,perms)
            nn,oo,no=dot(n,n),dot(o,o),dot(n,o)
            alpha=torch.ones_like(no)
            if self.mode=='budget':
                alpha=(.20*nn/(-no).clamp_min(1.e-20)).clamp(max=1.)
                alpha=torch.where(no<0.,alpha,1.)
            elif self.mode=='relax':
                cosine=(no/(nn*oo).clamp_min(1.e-32).sqrt()).clamp(-1.,1.)
                alpha=1.+cosine.clamp_max(0.)
            elif self.mode!='fixed':
                from .variant import select
                alpha=select(nn,oo,no,self.mode)
            for p,t in zip(params,aux):p.grad.add_(alpha*t)
            self.saved.append((tuple(p.clone() for p in params),n,o,[nn,oo,no,.5*alpha]))
    @torch.no_grad()
    def after(self):
        rows=[]
        for (params,perm),(was,n,o,pre) in zip(self.groups,self.saved):
            d=tuple(v-p for v,p in zip(was,params))
            dd,nd,od=dot(d,d),dot(d,n),dot(d,o)
            if self.mode in ['fixed','budget','relax']:
                out=[dd,nd,od,dd*0]
            else:
                from .variant import revise
                u=revise(d,n,o,self.mode,pre,dd,nd,od)
                if u is None:
                    out=[dd,nd,od,dd*0]
                else:
                    for p,du in zip(params,u):p.sub_(du)
                    actual=tuple(v-p for v,p in zip(was,params))
                    out=[dot(actual,actual),dot(actual,n),dot(actual,o),dot(u,u)]
            rows.append(torch.stack([*pre,dd,nd,od,*out]))
        self.buf.index_copy_(0,self.index,torch.stack(rows).unsqueeze(0))
        self.index.add_(1).remainder_(50)
        self.saved=[]
    def log(self,it):
        assert int(self.index)==0 and it==self.start+self.written+50
        for t,batch in enumerate(self.buf.cpu().tolist()):
            for name,v in zip(self.names,batch):
                self.csv.writerow([it-49+t,name,*v])
        self.row.flush()
        self.written+=50
