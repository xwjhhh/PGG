"""Continual experiment 31. All inputs are from the standard BlinkMimic policy interface."""
import torch
from torch import nn

class History(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.read = nn.Linear(297,64,bias=False)
        self.intent = nn.Linear(32,64,bias=False)
        self.write = nn.Linear(64,99,bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, o, z, raw, goal, q0, alpha):
        now = o[..., -1, :]
        x = [o[...,i,:] for i in (-2,-4,-10)]
        if self.mode == 'diff':
            x = [now-v for v in x]
        u = self.read(torch.cat(x,-1))
        delta = self.write(u*(1+torch.tanh(self.intent(z))))
        return torch.cat((o[..., :-1,:].flatten(-2),now+delta),-1)

def make_arch(name):
    if name in ('diff','level'):
        return History(name)
    raise ValueError(name)

def transplant(ck,pi,opt):
    """Append only fresh weights. Existing Adam and Muon groups preserve their order."""
    added = {k:v for k,v in pi.state_dict().items() if k.startswith('feedback.')}
    assert added and not (added.keys() & ck['pi'].keys())
    for key, prefix in [('pi',''),('pi_live',''),('pi_avg','module.')]:
        assert ck[key] is not None
        ck[key].update({prefix+k:v.detach().clone() for k,v in added.items()})
    names = {id(p):n for n,p in pi.named_parameters()}
    for role,optimizer in [('muon',opt.muon),('adam',opt.adam)]:
        old = ck['opt_pi'][role]
        group, = old['param_groups']
        params, = [g['params'] for g in optimizer.param_groups]
        m = len(group['params'])
        prev_names = [k for k in ck['pi_live'] if k in names.values() and not k.startswith('feedback.')]
        layers = {k for k in prev_names if k.split('.')[1] in ('2','4','6') and k.endswith('.weight')}
        assert [names[id(p)] for p in params[:m]] == [k for k in prev_names if (k in layers)==(role=='muon')]
        assert group['params']==list(range(m))
        for j,p in enumerate(params[:m]):
            assert old['state'][j]['momentum_buffer' if role=='muon' else 'exp_avg'].shape==p.shape
        if role=='muon':
            assert len(params)==m
        else:
            assert len(params)>m and all(names[id(p)].startswith('feedback.') for p in params[m:])
            group['params'].extend(range(m,len(params)))
        print('CL31 transfer checked',role,m,'previous,',len(params)-m,'added matrices',flush=True)
