"""Proposed E23 loss: train the foreground ranking and background decision separately."""
import torch
import torch.nn.functional as F


def split_action_loss(logits, labels, weights):
    """Return total, foreground-ranking, and presence losses for one object.

    Rank the 18 actions only on annotated foreground points. Train the
    foreground-vs-background decision with equal weight for both target groups
    when both are present. Use the original 19-way argmax at inference.
    """
    scores = logits.reshape(-1, 19)
    target = labels.reshape(-1)
    if target.numel() == 0 or target.numel() != scores.shape[0]:
        raise ValueError('Scores and labels must contain the same nonzero point count.')
    fg = target < 18
    bg = ~fg
    margin = scores[:, :18].amax(dim=1) - scores[:, 18]
    components = []
    ranking = scores.sum() * 0
    if fg.any():
        components.append(F.softplus(-margin[fg]).mean())
        ranking = F.cross_entropy(scores[fg, :18], target[fg], weight=weights[:18])
    if bg.any():
        components.append(F.softplus(margin[bg]).mean())
    presence = torch.stack(components).mean()
    return ranking + presence, ranking, presence
