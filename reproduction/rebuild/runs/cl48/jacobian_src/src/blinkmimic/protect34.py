"""Rehearse an old joint distribution, not old trajectories. Only train-time auxiliary."""
from pathlib import Path
import torch,copy,os,json,hashlib
import numpy as np
from torch.nn.functional import normalize

def r6(x):
    ab=x.unflatten(-1,(3,2))
    v=normalize(ab[...,0],dim=-1)
    y=ab[...,1]
    u=normalize(y-v*(v*y).sum(-1,keepdim=True),dim=-1)
    return torch.stack([v,u],-1).flatten(-2)

class Protection:
    def __init__(self,pi,avg,m,args,start):
        self.pi,self.m=pi,m
        self.d=Path(args.log_dir)
        self.mode=os.environ['MODE34']
        self.coef=float(os.environ['COEF34'])
        self.jac_coef=float(os.environ.get('JAC_COEF','0.18'))
        self.jac_eps=float(os.environ.get('JAC_EPS','0.03'))
        self.start=start
        assert start in range(500,3500,500) and args.iterations==start+500 and args.hist==10 and len(m.names)==(12,4,2,3,8,6,5)[start//500]
        assert self.mode in ('transfer','ideal')
        self.teacher=copy.deepcopy(avg).eval().requires_grad_(False)
        self.buf=torch.zeros(6,device=m.device)
        path=Path(os.environ['MOMENTS35'])
        meta=json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
        with np.load(path,allow_pickle=False) as data:
            self.mu,self.factor=(torch.from_numpy(data[k]).to(m.device) for k in ('mu','factor'))
        self.batch=512
        local=Path(os.environ['LOCAL36'])
        mm=json.loads(local.with_suffix('.json').read_text())
        assert mm['basis_sha256']==meta['sha256'] and mm['stage']==meta['stage']==start//500
        assert hashlib.sha256(local.read_bytes()).hexdigest()==mm['sha256']
        with np.load(local,allow_pickle=False) as data:
            assert np.isfinite(data['center']).all() and np.isfinite(data['var']).all()
            assert (data['var']>=0).all() and data['count'].tolist()==mm['counts']
            self.ncl=len(data["count"])
            assert self.ncl==mm["clusters"] and 0<=self.ncl<=7
            self.localrows=224 if self.ncl else 0
            self.globalrows=self.batch-self.localrows
            repeats=[(224//self.ncl)+int(c<224%self.ncl) for c in range(self.ncl)]
            self.centers=torch.from_numpy(np.repeat(data['center'],repeats,axis=0) if repeats else data['center']).to(m.device)
            self.std=torch.from_numpy(np.repeat(data['var'],repeats,axis=0) if repeats else data['var']).to(m.device).sqrt()
        assert self.centers.shape==self.std.shape==(self.localrows,256)
        assert self.centers.dtype==self.std.dtype==torch.float32
        # Separate reproducible noise source, leaving simulator/training RNG untouched.
        # Independent coordinates, precomputed in CPU memory. No old input or action rows.
        gen=torch.Generator(device='cpu').manual_seed(3434)
        self.noise=torch.randn(32768,256,generator=gen).to(m.device)
        jgen=torch.Generator(device='cpu').manual_seed(4242)
        jd=torch.randn(224,10,99,generator=jgen)
        jd[:,:,61:64]=0
        jd[:,:,93:]=0
        jd=jd/(jd.square().mean(dim=(1,2),keepdim=True).sqrt()+1e-6)
        self.jdir=jd.to(m.device)
        self.cursor=torch.zeros((),dtype=torch.long,device=m.device)
        self.row=torch.arange(self.batch,device=m.device)
        self.meta=dict(mode=self.mode,memory_sha256=meta['sha256'],memory_bytes=meta['bytes'],
                       coef=self.coef,batch=self.batch,bank=32768,noise_seed=3434,
                       max_scale=1.,design='coherent synthetic histories + ideal/current tracking residuals')
        self.meta.update(local_rule='fixed',local_method=mm['method'],local_sha256=mm['sha256'],
                         local_bytes=mm['bytes'],global_rows=self.globalrows,local_rows=self.localrows,clusters=self.ncl,per_cluster=repeats)
        (self.d/'distill.json').write_text(json.dumps(self.meta,indent=2))
        self.out=(self.d/'aux.csv').open('w')
        self.jacsum=torch.zeros((),device=m.device)
        self.out.write('iteration,mean_scale,weighted_mse,aux_loss,teacher_signal,discrepancy,inputs_shift,jac_mse\n')

    @torch.no_grad()
    def draw(self,h0,h):
        n=self.batch
        # Change the signs of half the latent coordinates each cycle without changing their distribution.
        idx=(self.cursor+self.row)%len(self.noise)
        z=self.noise[idx]
        cycle=torch.div(self.cursor,len(self.noise),rounding_mode='floor')
        signs=1.-2.*((cycle >> (torch.arange(256,device=z.device)%5)) & 1).float()
        z=z*signs
        if self.localrows:
            z=torch.cat((z[:self.globalrows],self.centers+self.std*z[self.globalrows:]),0)
        x=z@self.factor+self.mu
        self.cursor.add_(n)
        hbar=x[:,:990].reshape(n,10,99)
        g=x[:,990:].reshape(n,10,73)
        # Restore unit vectors and a valid pair of rotation columns.
        g=torch.cat([g[:,:,:3],r6(g[:,:,3:9]),g[:,:,9:]],-1).flatten(1)
        if self.mode=='ideal':
            obs=hbar
            scale=x.new_zeros(())
        else:
            # Reuse ONLY the mismatch relative to the current motion in the same feature convention.
            i=h['f'][:n]
            q=self.m.q[i]-self.pi.ref_q0
            dh=torch.cat([q,self.m.qd[i],self.m.root_w_local[i],-self.m.root_R[i,2,:],
                          q/self.pi.ref_alpha],-1)
            delta=h0[:n,:,:93]-dh
            # Half synthetic probes are ideal, half inherit the full current error.
            scale=(self.row%2).float().view(n,1,1)
            obs=torch.cat([hbar[:,:,:93]+scale*delta,torch.lerp(hbar[:,:,93:],h0[:n,:,93:],scale)],-1)
        obs=torch.cat([obs[:,:,:61], normalize(obs[:,:,61:64],dim=-1),obs[:,:,64:93],r6(obs[:,:,93:])],-1)
        return obs,g,scale.mean(),(obs-hbar).square().mean()

    def loss(self,h0,h,g0,f,a):
        obs,goal,scale,shift=self.draw(h0,h)
        with torch.no_grad():
            target=self.teacher(obs,goal)
        y=self.pi(obs,goal)
        diff=(y-target).square().mean(-1)
        loss=diff.mean()
        jloss=loss.new_zeros(())
        if self.localrows:
            x=obs[288:].detach()
            gg=goal[288:].detach()
            eps=self.jac_eps
            d=self.jdir[:x.shape[0]]
            with torch.no_grad():
                jt=(self.teacher(x+eps*d,gg)-self.teacher(x-eps*d,gg))/(2*eps)
            js=(self.pi(x+eps*d,gg)-self.pi(x-eps*d,gg))/(2*eps)
            jloss=(js-jt).square().mean()
        aux=self.coef*loss+self.jac_coef*jloss
        with torch.no_grad():
            self.jacsum.add_(jloss.detach())
            self.buf.add_(torch.stack([scale,loss,aux,target.square().mean(),diff.mean(),shift]))
        return aux

    def after(self):pass

    @torch.no_grad()
    def log(self,it):
        assert int(self.cursor)==self.batch*(it-self.start)
        v=(self.buf/50).cpu().tolist()+[float(self.jacsum/50)]
        self.jacsum.zero_()
        self.out.write(str(it)+','+','.join(map(str,v))+'\n')
        self.out.flush()
        self.buf.zero_()
