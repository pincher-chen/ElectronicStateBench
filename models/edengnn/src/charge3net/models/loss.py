"""Losses for residual charge-density training."""

import torch
from torch import nn


class SolverAlignedDCDLoss(nn.Module):
    """Electron-normalized DCD error plus a charge-conservation penalty.

    Random probes are sampled uniformly from each real-space grid.  Their
    Monte-Carlo integral therefore uses ``cell_volume / num_probes``.  The
    density term treats each structure equally after normalization by its
    electron count.  The neutrality term enforces the defining property of a
    difference charge density: its cell integral is zero.

    When batch metadata is absent, this falls back to ordinary L1 so that old
    evaluation utilities remain usable.
    """

    def __init__(self, density_weight=1.0, neutrality_weight=0.1):
        super().__init__()
        self.requires_batch = True
        self.density_weight = float(density_weight)
        self.neutrality_weight = float(neutrality_weight)

    def forward(self, prediction, target, batch=None):
        if batch is None or "total_charge_norm" not in batch:
            return torch.mean(torch.abs(prediction - target))

        if prediction.ndim == 3:
            # Charge channel only; spin-density conservation is a separate law.
            prediction = prediction[..., 0]
            target = target[..., 0]

        density_losses = []
        neutrality_losses = []
        for i, n_probe in enumerate(batch["num_probes"].reshape(-1)):
            n = int(n_probe.item())
            pred_i = prediction[i, :n]
            target_i = target[i, :n]
            volume = (
                batch["voxel_volume"].reshape(-1)[i]
                * batch["num_voxels"].reshape(-1)[i].to(prediction.dtype)
            )
            electron_norm = batch["total_charge_norm"].reshape(-1)[i].clamp_min(1e-12)
            integration_weight = volume / float(n)
            density_losses.append(
                torch.abs(pred_i - target_i).sum() * integration_weight / electron_norm
            )
            predicted_dcd_charge = pred_i.sum() * integration_weight
            neutrality_losses.append(torch.abs(predicted_dcd_charge) / electron_norm)

        density_loss = torch.stack(density_losses).mean()
        neutrality_loss = torch.stack(neutrality_losses).mean()
        return (
            self.density_weight * density_loss
            + self.neutrality_weight * neutrality_loss
        )
