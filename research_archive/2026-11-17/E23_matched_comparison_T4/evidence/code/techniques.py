"""Fixed T14 adaptations of ideas from Aff3DFunc, LM-AD, KD/TPC, and LASO."""
import torch
import torch.nn.functional as F

from adapter import ResidualAdapter, logits
from metrics import LABELS
from objective import split_action_loss

METHODS = ('e22_style', 'e23_split', 'contrastive', 'context', 'distillation', 'language')
SEEDS = (20261115, 20261116, 20261117)
PHRASES = ('grasp', 'contain something', 'lift', 'open', 'lay something on it',
           'sit on', 'support something', 'wrap a hand around', 'pour from', 'move',
           'display information', 'push', 'pull', 'listen to', 'wear', 'press', 'cut', 'stab')


def queries():
    return (LABELS + ['none'],
            [f'the part you would use to {p}' for p in PHRASES]+['none'],
            [f'where would you {p}?' for p in PHRASES]+['none'],
            [f'which region helps a person {p}?' for p in PHRASES]+['none'],
            [f'indicate the area that allows you to {p}' for p in PHRASES]+['none'])


def scores(adapter, f, text, scale, method):
    if method == 'context':
        # Query-conditioned object context, with no additional trainable parameters.
        # The four views remain independent when computing per-view context.
        base = logits(f, text, scale)
        attention = (base - base[..., -1:]).softmax(dim=-2)
        pooled = attention.transpose(-1, -2) @ f
        global_context = pooled.mean(dim=-2, keepdim=True)
        # Do not use the pooled background token as a foreground query.
        context = (base[..., :18].softmax(dim=-1) @ pooled[:, :18]) - global_context
        adapted = f + adapter.down(F.gelu(adapter.up(f + .25*context)))
        return logits(adapted, text, scale)
    return logits(adapter(f),text,scale)


def hard_negative_loss(s, y, weights):
    # Compact text-anchor contrastive adaptation; foreground only.
    z,t = s.reshape(-1,19), y.reshape(-1)
    fg=t<18
    if not fg.any():
        return z.sum()*0
    z,t=z[fg,:18],t[fg]
    positive=z.gather(1,t[:,None]).squeeze(1)
    negative=z.masked_fill(F.one_hot(t,18).bool(),-torch.inf).amax(1)
    return (F.relu(.5+negative-positive)*weights[t]).sum()/weights[t].sum()


def loss_for(method, s, y, weights, teacher=None):
    if method=='e22_style':
        return F.cross_entropy(s.reshape(-1,19),y.flatten(),weight=weights)
    loss,_,_=split_action_loss(s,y,weights)
    if method=='contrastive':
        loss=loss+.25*hard_negative_loss(s,y,weights)
    if method=='distillation':
        if teacher is None:
            raise ValueError('Frozen teacher scores are required.')
        # KL divided by the number of points, not by object or view.
        student=s.reshape(-1,19)/2
        targets=teacher.reshape(-1,19)/2
        loss=loss+.25*4*F.kl_div(student.log_softmax(-1),targets.softmax(-1),reduction='batchmean')
    return loss
