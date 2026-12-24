"""Learned face labels and symmetric same-operation affinities on a solid."""
import torch
from torch import nn


class RelationBlock(nn.Module):
    """Multi-head attention with geometric biases between every pair of faces."""

    def __init__(self,width,heads,dropout):
        super().__init__()
        self.heads=heads
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.write=nn.Sequential(nn.Linear(width,width),nn.Dropout(dropout))
        self.mix=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),
                               nn.Dropout(dropout),nn.Linear(width*2,width),nn.Dropout(dropout))

    def forward(self,x,bias):
        b,n,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        weights=(q @ k.transpose(-2,-1)) * (d//self.heads)**-.5 + bias
        values=(weights.softmax(-1) @ v).transpose(1,2).reshape(b,n,d)
        x=x+self.write(values)
        return x+self.mix(x)


class ProfileLinks(nn.Module):
    """Predict classes independently of query count, including unassigned faces.

    Self-pairs are not instance labels. The training loss excludes them and
    derives foreground from a separate 25-way semantic distribution.
    """

    def __init__(self,node_dim=64,pair_dim=50,width=96,links=24,heads=6,depth=3,dropout=.08):
        super().__init__()
        if width%heads or not depth:
            raise ValueError("Invalid relation dimensions")
        self.embed=nn.Sequential(nn.Linear(node_dim,width),nn.GELU(),nn.Linear(width,width))
        self.geometry=nn.Sequential(nn.Linear(pair_dim,links),nn.GELU())
        self.bias=nn.Linear(links,heads*depth)
        self.blocks=nn.ModuleList(RelationBlock(width,heads,dropout) for _ in range(depth))
        self.norm=nn.LayerNorm(width)
        self.semantic=nn.Linear(width,25)
        self.member=nn.Linear(width,links*2)
        self.contact=nn.Linear(links,links)
        self.score=nn.Sequential(nn.GELU(),nn.Linear(links,1))

    def forward(self,nodes,pairs,valid=None):
        x=self.embed(nodes)
        edge=self.geometry(pairs)
        bias=self.bias(edge).permute(0,3,1,2)
        if valid is not None:
            bias=bias.masked_fill(~valid[:,None,None,:],float("-inf"))
        for block,offset in zip(self.blocks,bias.chunk(len(self.blocks),dim=1)):
            x=block(x,offset)
        x=self.norm(x)
        a,b=self.member(x).chunk(2,dim=-1)
        link=self.contact(edge)+a[:,:,None]+a[:,None,:]+b[:,:,None]*b[:,None,:]
        logits=self.score(link).squeeze(-1)
        return self.semantic(x),.5*(logits+logits.transpose(1,2))


@torch.no_grad()
def link_posterior(models,features):
    dev=next(models[0].parameters()).device
    nodes,pairs=(torch.as_tensor(z,device=dev,dtype=torch.float32)[None] for z in features)
    scores=[model(nodes,pairs) for model in models]
    labels=torch.stack([s[0][0].softmax(-1) for s in scores]).mean(0)
    links=torch.stack([s[1][0].sigmoid() for s in scores]).mean(0)
    return labels.cpu().numpy(),links.cpu().numpy()
