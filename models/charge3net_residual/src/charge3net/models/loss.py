"""Losses for ABACUS DCD training."""

import torch
from torch import nn


class ElectronNormalizedDCDL1Loss(nn.Module):
    """DCD L1 normalized by total electrons of the converged charge density.

    The paper-style density metric for the reconstructed total charge is

        integral |pred_dcd - target_dcd| / N_e

    because rho_full_pred - rho_full_target equals pred_dcd - target_dcd.
    Random probes are sampled uniformly, so the integral is estimated with
    ``cell_volume / num_probes``.
    """

    requires_batch = True

    def forward(self, prediction, target, batch=None):
        if batch is None or "total_charge_norm" not in batch:
            return torch.mean(torch.abs(prediction - target))

        if prediction.ndim == 3:
            prediction = prediction[..., 0]
            target = target[..., 0]

        num_probes = batch["num_probes"].reshape(-1).to(prediction.dtype)
        voxel_volume = batch["voxel_volume"].reshape(-1).to(prediction.dtype)
        num_voxels = batch["num_voxels"].reshape(-1).to(prediction.dtype)
        total_charge = batch["total_charge_norm"].reshape(-1).to(prediction.dtype).clamp_min(1e-12)

        losses = []
        for i, n_probe in enumerate(num_probes):
            n = int(n_probe.item())
            integration_weight = voxel_volume[i] * num_voxels[i] / n_probe.clamp_min(1.0)
            losses.append(
                torch.abs(prediction[i, :n] - target[i, :n]).sum()
                * integration_weight
                / total_charge[i]
            )
        return torch.stack(losses).mean()
