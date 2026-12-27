"""Keep an ordinary dense network in the reflection-equivariant subspace.
Projection is done once per update outside the inference path."""
import math
import torch
from .reflection31 import Reflection
class Tie:
    def __init__(self, pi):
        self.pi=pi
        self.layers=[]
        dev=next(pi.parameters()).device
        r=Reflection().to(dev)
        def perm(fn,n):
            t=torch.arange(1,n+1,dtype=torch.float32,device=dev).view(1,n)
            t=fn(t).view(-1)
            ix=t.abs().long()-1
            sign=t.sign()
            assert torch.equal(ix[ix],torch.arange(n,device=dev))
            assert (sign*sign[ix]==1).all()
            return ix,sign
        def flat_hist(t):
            return r.history(t.unflatten(-1,(10,99))).flatten(-2)
        def swap(t):
            a,b=t.chunk(2,-1)
            return torch.cat((b,a),dim=-1)
        def fuse(t):
            return torch.cat((swap(t[...,:32]),flat_hist(t[...,32:])),dim=-1)
        self.obs=perm(r.history,99)
        self.goal=perm(r.goal,730)
        self.independent=0
        for layers,in_fn,out_fn in [(pi.enc,r.goal,swap),(pi.dec,fuse,r.joints)]:
            for i in (0,2,4,6,8):
                layer=layers[i]
                in_p,in_s=perm(in_fn if i==0 else swap,layer.in_features)
                out_p,out_s=perm(out_fn if i==8 else swap,layer.out_features)
                self.layers.append((layer,in_p,in_s,out_p,out_s))
                self.independent+=layer.weight.numel()//2+int(((out_p>torch.arange(len(out_p),device=dev)) | ((out_p==torch.arange(len(out_p),device=dev)) & (out_s==1))).sum())
    @torch.no_grad()
    def project(self,init=False):
        for layer,i,si,j,sj in self.layers:
            w,b=layer.weight,layer.bias
            other=w.index_select(0,j).index_select(1,i)*si*sj[:,None]
            w.add_(other).mul_(math.sqrt(.5) if init else .5)
            b.add_(b[j]*sj).mul_(.5)
    @torch.no_grad()
    def norm(self):
        for n,(ix,sg) in [(self.pi.obs_norm,self.obs),(self.pi.goal_norm,self.goal)]:
            mu=n.mean;v=n.var
            mu1=mu[ix]*sg
            v.copy_(.5*(v+v[ix])+.25*(mu-mu1).square())
            mu.copy_(.5*(mu+mu1))
