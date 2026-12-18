"""InfraOcc adaptation of the public BEVDet-Occ occupancy objectives.

The published source combines voxel classification, semantic/geometric
scaling, and Lovasz. We use weighted CE for voxel classification and sample
Lovasz voxels to fit one 24 GB GPU. This differs from the unreleased InfraOcc
baseline.
"""

import torch
from torch.nn import functional as F


def lovasz_grad(sorted_fg):
    count = len(sorted_fg)
    positives = sorted_fg.sum()
    intersection = positives - sorted_fg.cumsum(0)
    union = positives + (1 - sorted_fg).cumsum(0)
    jaccard = 1 - intersection / union.clamp_min(1)
    if count > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1].clone()
    return jaccard


def sampled_lovasz(probabilities, target, max_voxels=32768):
    channels = probabilities.shape[1]
    flat_probs = probabilities.permute(0, 2, 3, 4, 1).reshape(-1, channels)
    flat_target = target.reshape(-1)
    if len(flat_target) > max_voxels:
        indices = torch.randint(len(flat_target), (max_voxels,), device=target.device)
        flat_probs, flat_target = flat_probs[indices], flat_target[indices]
    losses = []
    for cls in range(channels):
        foreground = (flat_target == cls).float()
        if not foreground.any():
            continue
        errors = (foreground - flat_probs[:, cls]).abs()
        sorted_errors, permutation = torch.sort(errors, descending=True)
        losses.append(torch.dot(sorted_errors, lovasz_grad(foreground[permutation])))
    return torch.stack(losses).mean() if losses else probabilities.sum() * 0


def scale_losses(probabilities, target, empty_idx=17):
    eps = 1e-5
    occupied_gt = (target != empty_idx).float()
    occupied_prob = 1.0 - probabilities[:, empty_idx]
    occupied_overlap = (occupied_gt * occupied_prob).sum()
    precision = occupied_overlap / occupied_prob.sum().clamp_min(eps)
    recall = occupied_overlap / occupied_gt.sum().clamp_min(eps)
    specificity = (((1 - occupied_gt) * (1 - occupied_prob)).sum() /
                   (1 - occupied_gt).sum().clamp_min(eps))
    geo = -torch.log(precision.clamp_min(eps)) - torch.log(recall.clamp_min(eps)) - torch.log(specificity.clamp_min(eps))
    semantic = []
    for cls in range(empty_idx):
        target_cls = (target == cls).float()
        if not target_cls.any():
            continue
        pred_cls = probabilities[:, cls]
        overlap = (pred_cls * target_cls).sum()
        p = overlap / pred_cls.sum().clamp_min(eps)
        r = overlap / target_cls.sum().clamp_min(eps)
        s = (((1 - pred_cls) * (1 - target_cls)).sum() /
             (1 - target_cls).sum().clamp_min(eps))
        semantic.append(-torch.log(p.clamp_min(eps)) - torch.log(r.clamp_min(eps)) - torch.log(s.clamp_min(eps)))
    sem = torch.stack(semantic).mean() if semantic else probabilities.sum() * 0
    return geo, sem


def occupancy_loss(logits, target, class_weights):
    logits = logits.float()
    ce = F.cross_entropy(logits, target, weight=class_weights.float())
    probs = logits.softmax(dim=1)
    geo, sem = scale_losses(probs, target)
    lovasz = sampled_lovasz(probs, target)
    # Source loss components are retained; weights here are a single-GPU
    # stability adaptation, not claimed to be the hidden InfraOcc config.
    return ce + 0.2 * (geo + sem + lovasz)
