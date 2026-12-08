"""Parameter-matched text/point query adaptation; not a full LM-AD model."""
import math
import torch
from torch import nn
from torch.nn import functional as F

METHODS=('residual','query')
DIM=64

class SmallHead(nn.Module):
    def __init__(self,method):
        super().__init__()
        if method not in METHODS:raise ValueError('Unknown method')
        self.method=method
        self.up=nn.Linear(512,DIM)
        self.down=nn.Linear(DIM,512)
        nn.init.zeros_(self.down.weight);nn.init.zeros_(self.down.bias)
    def forward(self,features,text):
        z=self.up(features)
        if self.method=='query':
            # Same learned projection for frozen action tokens and point features.
            # The text and geometry backbones stay frozen. Each view is independent.
            q=F.linear(text[:,:18].T,self.up.weight,self.up.bias)
            affinity=torch.einsum('bnd,cd->bnc',z,q)/math.sqrt(DIM)
            # Action queries attend to points, yielding 18 per-view context tokens.
            tokens=affinity.softmax(dim=1).transpose(1,2)@z
            # Points attend back to those action-context tokens. Fixed residual gain.
            context=affinity.softmax(dim=-1)@tokens
            z=z+.25*(context-z.mean(dim=1,keepdim=True))
        return features+self.down(F.gelu(z))
