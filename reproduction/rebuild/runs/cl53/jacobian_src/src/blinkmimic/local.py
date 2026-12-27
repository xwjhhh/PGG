import torch,math
from torch import nn
def context(g):
    seq=g.view(-1,10,73)
    # Two horizons of reference poses, body orientation/velocity and mean upcoming velocity
    return torch.cat((seq[:,0,3:9],seq[:,0,9:15]*.3,seq[:,0,15:44],seq[:,8,15:44],seq[:,:,44:].mean(1)),1)
def features(x,k,b):
    return torch.relu(x@k+b)
def keys(dev):
    g=torch.Generator(device='cpu').manual_seed(737)
    return torch.randn(99,768,generator=g).to(dev)*.27,torch.randn(768,generator=g).to(dev)*.3
def stats(m):
    k,b=keys(m.device)
    A=torch.zeros(769,769,device=m.device,dtype=torch.float64)
    for ix in torch.arange(m.num_frames,device=m.device).split(4096):
        z=features(context(m.goal(ix,10)),k,b)
        z=torch.cat((z,torch.ones_like(z[:,:1])),1).double()
        A+=z.T@z
    return A/m.num_frames
