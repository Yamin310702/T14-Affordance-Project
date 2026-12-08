"""Fixed E28 objectives; supervised masks use TRAINING labels only."""
import torch
import torch.nn.functional as F
BG_WEIGHT=0.25
KD_WEIGHT=0.5
TEMPERATURE=2.0

def teacher_targets(clean_scores,labels):
 """Use frozen E24 clean predictions only where its top-1 label is correct."""
 with torch.no_grad():
  return (F.softmax(clean_scores/TEMPERATURE,dim=-1).detach(),(clean_scores.argmax(-1)==labels).detach())

def objective(scores,labels,weights,method,teacher=None):
 if method not in ('noise_aug','bg_protect','bg_teacher'):raise ValueError('Unknown arm')
 ce=F.cross_entropy(scores.reshape(-1,19),labels.reshape(-1),weight=weights)
 zero=scores.sum()*0.
 background=zero;consistency=zero
 if method!='noise_aug':
  bg=labels==18
  if bg.any():background=(1-F.softmax(scores,dim=-1)[...,18])[bg].mean()
 if method=='bg_teacher':
  if teacher is None:raise ValueError('Teacher targets required')
  probabilities,mask=teacher
  if probabilities.shape!=scores.shape or mask.shape!=labels.shape:raise ValueError('Teacher/point alignment mismatch')
  if probabilities.requires_grad or mask.requires_grad:raise ValueError('Teacher must be detached')
  if mask.any():
   kl=F.kl_div(F.log_softmax(scores/TEMPERATURE,dim=-1),probabilities,reduction='none').sum(-1)*TEMPERATURE**2
   consistency=kl[mask].mean()
 total=ce+BG_WEIGHT*background+KD_WEIGHT*consistency
 return total,{'total':total,'ce':ce,'background':background,'consistency':consistency}
