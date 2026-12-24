"""Equation-level port of GO-MPC's forked MlpLstmPolicy (not SB3 LstmPolicy).
TF LSTMCell gate order i,j,f,o; forget_bias=1; no peepholes/projection.
The recurrence scans obstacle slots within each observation. State also carries
between decisions; PPO reuses stored per-decision states as upstream does.
"""
import numpy as np
import torch
from torch import nn

class ExactGOMPCNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.unused_pi_fc0 = nn.Linear(87,64)
        self.unused_pi_fc1 = nn.Linear(64,64)
        self.kernel = nn.Parameter(torch.empty(265,1024))
        self.bias = nn.Parameter(torch.zeros(1024))
        self.layer1 = nn.Linear(262,256)
        self.layer2 = nn.Linear(256,256)
        self.pi = nn.Linear(256,2)
        self.vf = nn.Linear(256,1)
        self.q = nn.Linear(256,2) # instantiated upstream but unused by PPO
        self.logstd = nn.Parameter(torch.zeros(1,2))
        nn.init.xavier_uniform_(self.kernel)
        for layer in (self.layer1,self.layer2):
            nn.init.xavier_uniform_(layer.weight); nn.init.zeros_(layer.bias)
        for layer,scale in ((self.unused_pi_fc0,2**.5),(self.unused_pi_fc1,2**.5),(self.pi,1.),(self.vf,1.),(self.q,1.)):
            # Stable Baselines initializes [input,output] via NumPy SVD.
            shape=(layer.in_features,layer.out_features)
            a=np.random.normal(size=shape);u,_,v=np.linalg.svd(a,full_matrices=False)
            w=u if u.shape==shape else v
            layer.weight.data.copy_(torch.tensor((scale*w).T,dtype=torch.float32))
            nn.init.zeros_(layer.bias)
    def forward(self,obs,state,done,seq_length):
        if obs.shape[-1]!=87: raise ValueError('Expected original 6+9*9 inputs')
        c,h=(state*(1-done[:,None])).chunk(2,dim=1)
        obstacles=obs[:,6:].reshape(-1,9,9)
        for k in range(9):
            i,j,f,o=(torch.cat((obstacles[:,k],h),1)@self.kernel+self.bias).chunk(4,dim=1)
            cn=c*torch.sigmoid(f+1.)+torch.sigmoid(i)*torch.tanh(j)
            hn=torch.tanh(cn)*torch.sigmoid(o)
            active=(k<seq_length)[:,None]
            c=torch.where(active,cn,c);h=torch.where(active,hn,h)
        z=torch.relu(self.layer1(torch.cat((obs[:,:6],h),1)))
        z=torch.relu(self.layer2(z))
        return self.pi(z),self.vf(z).squeeze(-1),torch.cat((c,h),1)
    def distribution(self,obs,state,done,seq_length):
        mean,value,state=self(obs,state,done,seq_length)
        return torch.distributions.Normal(mean,self.logstd.exp().expand_as(mean)),value,state
