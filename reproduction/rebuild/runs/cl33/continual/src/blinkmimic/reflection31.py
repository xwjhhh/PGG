"""Reflection in the sagittal plane, on the un-normalized BlinkMimic G1 interface."""
import torch
from torch import nn
from .robot import get_robot
from .mirror import Mirror
class Reflection(nn.Module):
    def __init__(self):
        super().__init__()
        robot=get_robot('g1')
        m=Mirror(robot,{},'cpu')
        assert list(m.perm)==list(range(6,12))+list(range(6))+[12,13,14]+list(range(22,29))+list(range(15,22))
        assert torch.equal(m.joints(torch.tensor(robot.default_joint_pos_list())),torch.tensor(robot.default_joint_pos_list()))
        assert torch.equal(torch.tensor(robot.action_scale_list())[m.perm],torch.tensor(robot.action_scale_list()))
        polar=torch.tensor([1.,-1.,1.])
        ori=torch.tensor([1.,-1.,-1.,1.,1.,-1.])
        self.register_buffer("sign",m.sign,persistent=False)
        self.register_buffer("imu",torch.cat([-polar,polar]),persistent=False)
        self.register_buffer("rel",ori,persistent=False)
        self.register_buffer("root",torch.cat([polar,ori,polar,-polar]),persistent=False)
    def joints(self,q):
        return torch.cat((q[...,6:12],q[...,:6],q[...,12:15],q[...,22:29],q[...,15:22]),-1)*self.sign
    def history(self,h):
        return torch.cat((self.joints(h[...,:29]),self.joints(h[...,29:58]),h[...,58:64]*self.imu,
                          self.joints(h[...,64:93]),h[...,93:]*self.rel),-1)
    def goal(self,g):
        r=g.unflatten(-1,(10,73))
        return torch.cat((r[...,:15]*self.root,self.joints(r[...,15:44]),self.joints(r[...,44:73])),-1).flatten(-2)
