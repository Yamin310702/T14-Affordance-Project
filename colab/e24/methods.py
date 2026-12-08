"""Matched E24 methods. Paper-inspired ablations, not official reproductions."""
import torch
from torch import nn
from torch.nn import functional as F

from adapter import ResidualAdapter, logits
from objective import split_action_loss

METHODS = ('weighted_ce', 'split_loss', 'contrastive', 'context', 'distillation')
SEEDS = (20261115, 20261116, 20261117)
EPOCHS = (2, 5, 10)


class ContextAdapter(ResidualAdapter):
    """Use equally weighted views for object context, then score canonical actions."""
    def __init__(self):
        super().__init__()
        self.context = nn.Linear(512, 64, bias=False)
        self.action_gate = nn.Parameter(torch.zeros(()))

    def forward(self, f):
        global_feature = f.mean(dim=(0,1), keepdim=True)
        return f + self.down(F.gelu(self.up(f) + self.context(global_feature)))


def make_adapter(method, seed, device):
    if method not in METHODS:
        raise ValueError(method)
    torch.manual_seed(seed)
    return (ContextAdapter() if method=='context' else ResidualAdapter()).to(device)


def predict_scores(net, f, text, scale):
    if net is None:
        return logits(f,text,scale)
    z=net(f)
    out=logits(z,text,scale)
    if isinstance(net,ContextAdapter):
        # Mean canonical compatibility for each action becomes an object prior.
        # The none score is untouched by this explicit prior.
        prior=logits(f.mean((0,1),keepdim=True),text,scale)[..., :18]
        out=out+F.pad(net.action_gate.tanh()*prior,(0,1))
    return out


def sample_foreground(z, y, rng, max_per_action=16):
    samples, tags=[],[]
    flat=z.reshape(-1,512)
    yf=y.flatten()
    for c in yf.unique().tolist():
        if c==18:
            continue
        ix=(yf==c).nonzero().flatten()
        selected=rng.choice(len(ix),size=min(len(ix),max_per_action),replace=False)
        chosen=ix[torch.as_tensor(selected,device=ix.device)]
        samples.append(flat[chosen])
        tags.append(yf[chosen])
    if samples:
        return torch.cat(samples),torch.cat(tags)
    return flat[:0],yf[:0]


def cross_object_supcon(samples):
    """SupCon on sampled foreground points from distinct training objects."""
    fs,ys,obs=zip(*[(f,y,torch.full_like(y,i)) for i,(f,y) in enumerate(samples)])
    f,y,obj=torch.cat(fs),torch.cat(ys),torch.cat(obs)
    if len(f)<2:
        return f.sum()*0
    valid=obj[:,None]!=obj[None,:]
    positive=valid&(y[:,None]==y[None,:])
    has_pos=positive.any(-1)
    if not has_pos.any():
        return f.sum()*0
    f=F.normalize(f,dim=-1)
    score=(f@f.T)/.10
    score,valid,positive=score[has_pos],valid[has_pos],positive[has_pos]
    log_den=torch.logsumexp(score.masked_fill(~valid,-torch.inf),dim=-1)
    mean_positive=(score*positive).sum(-1)/positive.sum(-1)
    return (log_den-mean_positive).mean()


def batch_loss(method, net, batch, text, scale, weights, rng, teacher=None):
    primary=[]; samples=[]; kd=[]
    for f,y in batch:
        if method=='contrastive':
            z=net(f)
            pred=logits(z,text,scale)
            samples.append(sample_foreground(z,y,rng))
        else:
            pred=predict_scores(net,f,text,scale)
        if method=='weighted_ce':
            primary.append(F.cross_entropy(pred.reshape(-1,19),y.flatten(),weight=weights))
        else:
            primary.append(split_action_loss(pred,y,weights)[0])
        if method=='distillation':
            if teacher is None:
                raise ValueError('The locked teacher is required.')
            with torch.no_grad():
                target=logits(teacher(f),text,scale)
            # Transfer the teacher's distribution only when its hard answer is correct.
            trusted=target.argmax(-1)==y
            if trusted.any():
                kd.append(F.kl_div(F.log_softmax(pred[trusted]/2,dim=-1),
                                   F.softmax(target[trusted]/2,dim=-1),reduction='batchmean')*4)
            else:
                kd.append(pred.sum()*0)
    loss=torch.stack(primary).mean()
    aux=loss.new_zeros(())
    if method=='contrastive':
        aux=cross_object_supcon(samples)
    elif method=='distillation':
        aux=torch.stack(kd).mean()
    return loss+(.10 if method=='contrastive' else .25)*aux,aux
