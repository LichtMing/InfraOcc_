from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def build_linear_predictor(
        in_channels: int,
        hidden_channels: int,
        out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_channels, hidden_channels),
        nn.Softplus(),
        nn.Linear(hidden_channels, out_channels),
    )


def flip_sample_by_bda(
        sample: torch.Tensor,
        aug: torch.Tensor,
        channel_last: bool = False) -> torch.Tensor:
    if channel_last:
        x_dim = -2
        y_dim = -3
    else:
        x_dim = -1
        y_dim = -2
    if float(aug[0, 0]) < 0:
        sample = torch.flip(sample, dims=(x_dim,))
    if float(aug[1, 1]) < 0:
        sample = torch.flip(sample, dims=(y_dim,))
    return sample


def align_batch_to_canonical(
        tensor: Optional[torch.Tensor],
        bda_mat: Optional[torch.Tensor],
        channel_last: bool = False) -> Optional[torch.Tensor]:
    if tensor is None or bda_mat is None:
        return tensor
    if bda_mat.dim() == 2:
        bda_mat = bda_mat.unsqueeze(0)
    if tensor.shape[0] != bda_mat.shape[0]:
        return tensor
    aligned_tensor = tensor.clone()
    for batch_index, aug in enumerate(bda_mat):
        aligned_tensor[batch_index] = flip_sample_by_bda(
            aligned_tensor[batch_index],
            aug,
            channel_last=channel_last)
    return aligned_tensor
