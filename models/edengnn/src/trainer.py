# Copyright (c) 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 - Patent Rights - Ownership by the Contractor (May 2014).
import os
from pathlib import Path
import logging
import time
import shutil
import csv

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import numpy as np

from .charge3net.models.densitymodel import PainnDensityModel
from .charge3net.models.e3 import EdenGNNDensityModel, PaperEdenGNNDensityModel
from .utils import predictions as pred_utils

class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        criterion,
        log_dir: str,
        gpu_id: int,
        global_rank: int,
        load_checkpoint_path=None,
        log_steps=50,
    ):
        self.local_rank = gpu_id
        self.global_rank = global_rank
        self.model = model.to(self.local_rank)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.scheduler_is_plateau = isinstance(
            scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
        )

        self.start_epoch = 0
        self.step = 0
        self.best_nmape = float("inf")

        if load_checkpoint_path is not None:
            assert Path(load_checkpoint_path).exists(), f"file {load_checkpoint_path} does not exist"
            print(f"Loading checkpoint {load_checkpoint_path}")
            self._load_checkpoint(load_checkpoint_path)

        self.log_dir = Path(log_dir)
        
        # add slurm job to log directory (if using slurm)
        if "SLURM_JOB_ID" in os.environ:
            job_id = os.environ["SLURM_JOB_ID"]
            if "SLURM_ARRAY_TASK_ID" in os.environ:
                job_id += '_' + os.environ['SLURM_ARRAY_TASK_ID']
            self.log_dir = self.log_dir / job_id

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_steps = log_steps
        self.checkpoint_path = self.log_dir / "checkpoint.pt"
        self.metrics_csv = self.log_dir / "csv_logs" / "metrics.csv"

        if self.local_rank == 0 and self.global_rank == 0:
            # setup tensorboard and print logging
            self.tensorboard = SummaryWriter(self.log_dir)
            logging.basicConfig(
                level=logging.DEBUG,
                format="%(asctime)s [%(levelname)-5.5s]  %(message)s",
                handlers=[logging.FileHandler(self.log_dir / "log.txt"), logging.StreamHandler()],
            )

        self.model = DDP(self.model, device_ids=[self.local_rank])

    def _append_metrics_csv(self, row):
        if not (self.local_rank == 0 and self.global_rank == 0):
            return

        fieldnames = [
            "epoch",
            "step",
            "train/loss",
            "val/IntegralNormalizedMeanAbsoluteError",
            "val/EpsilonMAE",
            "val/DCDRelativeMAE",
            "val/DCDChargeErrorElectrons",
            "lr",
        ]
        self.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.metrics_csv.exists()
        with self.metrics_csv.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=f"cuda:{self.local_rank}")
        if "pytorch-lightning_version" in checkpoint: return self._load_checkpoint_legacy(checkpoint)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]
        self.best_nmape = checkpoint.get("best_nmape", float("inf"))

    def _load_checkpoint_legacy(self, checkpoint):
        # loads old lightning checkpoints
        self.model.load_state_dict({k.replace("network.", ""): v for k, v in checkpoint["state_dict"].items()})
        self.optimizer.load_state_dict(checkpoint["optimizer_states"][0])
        self.scheduler.load_state_dict(checkpoint["lr_schedulers"][0])
        self.start_epoch = checkpoint["epoch"]
        self.step = checkpoint["global_step"]

    def _save_checkpoint(self, epoch):
        checkpoint = {
            "epoch": epoch,
            "step": self.step,
            "model": self.model.module.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_nmape": self.best_nmape,
        }
        torch.save(checkpoint, self.checkpoint_path)

    def _train_epoch(self, max_steps, epoch):
        for batch in self.train_dl:
            if self.step >= max_steps:
                break
            batch = self._to_device(batch)
            output = self.model(batch)
            loss = self._compute_loss(output, batch["probe_target"], batch)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if not self.scheduler_is_plateau:
                self.scheduler.step()
            self.step += 1

            if self.local_rank == 0 and self.global_rank == 0:
                # logging/checkpointing on rank 0 (otherwise would repeat on each node)
                if self.step % self.log_steps == 0:
                    last_lr = self.optimizer.param_groups[-1]['lr']
                    logging.info(f"step: {self.step} train/loss: {loss.item():.6f} lr: {last_lr:.6f}")
                    self.tensorboard.add_scalar("train/loss", loss.item(), global_step=self.step)
                    self.tensorboard.add_scalar("lr", last_lr, global_step=self.step)
                    self.tensorboard.flush()
                    self._append_metrics_csv({
                        "epoch": epoch,
                        "step": self.step,
                        "train/loss": loss.item(),
                        "lr": last_lr,
                    })

    def _compute_loss(self, output, target, batch=None):
        """Call batch-aware objectives without breaking standard torch losses."""
        if batch is not None and getattr(self.criterion, "requires_batch", False):
            return self.criterion(output, target, batch)
        return self.criterion(output, target)


    def _to_device(self, batch):
        # Moves batch (dict of tensors) to proper device
        return {
            k: v.to(self.local_rank) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    @torch.no_grad()
    def _valid_epoch(self):
        total_dcd_nmape, total_epsilon_mae = 0.0, 0.0
        total_charge_error, total_count = 0.0, 0
        for batch in self.valid_dl:
            batch = self._to_device(batch)
            preds = self.model(batch)
            diff = batch["probe_target"] - preds
            abs_diff = torch.abs(diff).sum(1)
            dcd_nmape = abs_diff / torch.abs(batch["probe_target"]).sum(1).clamp_min(1e-12) * 100.
            total_dcd_nmape += dcd_nmape.sum(0)

            if "total_charge_norm" in batch:
                probe_scale = (
                    batch["voxel_volume"].reshape(-1)
                    * batch["num_voxels"].reshape(-1).to(batch["voxel_volume"].dtype)
                    / batch["num_probes"].reshape(-1).to(batch["voxel_volume"].dtype)
                )
                epsilon_mae = (
                    abs_diff
                    * probe_scale
                    / batch["total_charge_norm"].reshape(-1).clamp_min(1e-12)
                    * 100.
                )
                total_epsilon_mae += epsilon_mae.sum(0)
                pred_charge = preds.sum(1) * probe_scale
                total_charge_error += torch.abs(pred_charge).sum(0)
            else:
                total_epsilon_mae += dcd_nmape.sum(0)
            total_count += dcd_nmape.shape[0]

        if dist.is_available() and dist.is_initialized():
            if not torch.is_tensor(total_dcd_nmape):
                total_dcd_nmape = torch.tensor(total_dcd_nmape, device=self.local_rank)
            if not torch.is_tensor(total_epsilon_mae):
                total_epsilon_mae = torch.tensor(total_epsilon_mae, device=self.local_rank)
            if not torch.is_tensor(total_charge_error):
                total_charge_error = torch.tensor(total_charge_error, device=self.local_rank)
            total_count = torch.tensor(float(total_count), device=self.local_rank)
            dist.all_reduce(total_dcd_nmape, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_epsilon_mae, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_charge_error, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_count, op=dist.ReduceOp.SUM)

        dcd_nmape = total_dcd_nmape / total_count
        epsilon_mae = total_epsilon_mae / total_count
        charge_error = total_charge_error / total_count
        if len(epsilon_mae.shape): # add spin metrics
            return  {
                "val/IntegralNormalizedMeanAbsoluteError": epsilon_mae[0].item(),
                "val/EpsilonMAE": epsilon_mae[0].item(),
                "val/DCDRelativeMAE": dcd_nmape[0].item(),
                "val/DCDChargeErrorElectrons": charge_error[0].item(),
                "val_spin/IntegralNormalizedMeanAbsoluteError": epsilon_mae[1].item(),
            }
        return {
            "val/IntegralNormalizedMeanAbsoluteError": epsilon_mae.item(),
            "val/EpsilonMAE": epsilon_mae.item(),
            "val/DCDRelativeMAE": dcd_nmape.item(),
            "val/DCDChargeErrorElectrons": charge_error.item(),
        }
        

    def fit(self, train_dl, valid_dl, steps):

        self.train_dl = train_dl
        self.valid_dl = valid_dl

        epoch = self.start_epoch
        while self.step < steps:
            self.train_dl.sampler.set_epoch(epoch)
            self.model.train()
            self._train_epoch(steps, epoch)
            self.model.eval()
            metrics = self._valid_epoch()

            if self.scheduler_is_plateau:
                self.scheduler.step(metrics["val/IntegralNormalizedMeanAbsoluteError"])

            if self.local_rank == 0 and self.global_rank == 0:
                # logging/checkpointing on rank 0 (otherwise would repeat on each node)
                logging.info(f"step: {self.step} {' '.join(f'{k}: {v:.4f}' for k, v in metrics.items())}")
                for k, v in metrics.items(): self.tensorboard.add_scalar(k, v, global_step=self.step)
                self.tensorboard.flush()
                self._append_metrics_csv({
                    "epoch": epoch,
                    "step": self.step,
                    "val/IntegralNormalizedMeanAbsoluteError": metrics["val/IntegralNormalizedMeanAbsoluteError"],
                    "val/EpsilonMAE": metrics.get("val/EpsilonMAE"),
                    "val/DCDRelativeMAE": metrics.get("val/DCDRelativeMAE"),
                    "val/DCDChargeErrorElectrons": metrics.get("val/DCDChargeErrorElectrons"),
                    "lr": self.optimizer.param_groups[-1]["lr"],
                })
                
                if metrics["val/IntegralNormalizedMeanAbsoluteError"] <= self.best_nmape:
                    self.best_nmape = metrics["val/IntegralNormalizedMeanAbsoluteError"]
                    self._save_checkpoint(epoch)

            epoch += 1



    @torch.no_grad()
    def test(self, test_dl, cube_dir=None, max_predict_batch_probes=2500):
        self.model.eval()
        tmp_nmape_dir = self.log_dir / ".tmp_nmape"
        tmp_nmape_dir.mkdir(exist_ok=True)

        if cube_dir is not None:
            cube_dir = Path(cube_dir) / "cubes"
            cube_dir.mkdir(exist_ok=True, parents=True)
            tmp_cube_dir = self.log_dir / ".tmp_cubes"
            tmp_cube_dir.mkdir(exist_ok=True)

        for i, batch in enumerate(test_dl):
            if self.local_rank == 0 and self.global_rank == 0:
                logging.info(f"testing {i} / {len(test_dl)} (rank 0)")

            # write out nmape (or partial nmape)
            predictions = self._test_step(batch, max_predict_batch_probes)
            # TODO: handle spin density here (should only compute with preds[:, :, 0] and targets[:, :, 0]
            diff_sum, targ_sum = pred_utils.compute_nmape_components(predictions["preds"], predictions["targets"])
            out_dict = {
                "diff_sum": diff_sum,
                "target_sum": targ_sum,
                "num_probes": torch.prod(torch.tensor(predictions["preds"].shape)).item(),
                "filename": predictions["filename"],
                "probe_offset": predictions["probe_offset"].item(),
                "grid_shape": predictions["grid_shape"].tolist(),
                "time": predictions["time"]
            }
            torch.save(out_dict, tmp_nmape_dir / f"pred_{predictions['filename']}_offset_{predictions['probe_offset']}.pt")

            if cube_dir is None:
                continue

            # write out cubes (or partial cubes)
            preds = predictions["preds"].cpu().numpy()
            grid_shape = predictions["grid_shape"].cpu()

            if not predictions["partial"]:
                cube = preds.reshape(grid_shape.numpy())
                np.save(cube_dir / f"{predictions['filename']}.npy", cube)
            else:
                out_dict = {
                    "density": preds,
                    "grid_shape": grid_shape,
                    "probe_offset": predictions["probe_offset"].item(),
                    "filename": predictions["filename"],
                }
                torch.save(out_dict, tmp_cube_dir / f"pred_{predictions['filename']}_offset_{predictions['probe_offset']}.pt")
            

        # End of testing, once all nodes have finished
        torch.distributed.barrier()
        if self.local_rank == 0 and self.global_rank == 0:
            preds = [torch.load(f, map_location=self.local_rank) for f in tmp_nmape_dir.iterdir() if "pred" in f.name]
            pred_utils.save_preds(preds, self.log_dir)
            if cube_dir is not None:
                pred_utils.combine_partial_cubes(tmp_cube_dir, cube_dir)

            # cleanup
            shutil.rmtree(tmp_nmape_dir)
            if cube_dir is not None:
                shutil.rmtree(tmp_cube_dir)
                
    def _test_step(self, batch, max_predict_batch_probes):
        start_time = time.time()
            
        # see NOTE below
        batch = self._to_device(batch)

        if batch["num_probes"] > max_predict_batch_probes:            
            all_loss, all_preds, all_targets, atom_repr = [], [], [], None


            for i, sub_batch in enumerate(pred_utils.split_batch(batch, max_predict_batch_probes)):
                # NOTE: much slower to move sub-batch one at a time instead of all at once above
                # sub_batch = self._to_device(sub_batch)

                # if self.local_rank == 0 and self.global_rank == 0:
                #     logging.info(f"sub-batch {i} (rank 0)")

                # atom representations only need to be calculated once
                if atom_repr is None:
                    atom_repr = self.model.module.atom_model(sub_batch)
                if isinstance(self.model.module, PainnDensityModel):
                    # PaiNN takes (scalar, vector) tuple as two args
                    outputs = self.model.module.probe_model(sub_batch, *atom_repr)
                elif isinstance(self.model.module, (EdenGNNDensityModel, PaperEdenGNNDensityModel)):
                    # EdenGNN's atom encoder returns all interaction states,
                    # while its final density layer consumes only the last one.
                    outputs = self.model.module.probe_model(sub_batch, atom_repr[-1])
                    if self.model.module.spin:
                        spin_up = outputs[:, :, 0].clone()
                        spin_down = outputs[:, :, 1].clone()
                        outputs[:, :, 0] = spin_up + spin_down
                        outputs[:, :, 1] = spin_up - spin_down
                else:
                    outputs = self.model.module.probe_model(sub_batch, atom_repr)

                loss = self._compute_loss(outputs, sub_batch["probe_target"], sub_batch)
                all_loss.append(loss)
                all_preds.append(outputs)
                all_targets.append(sub_batch["probe_target"])

            preds = torch.cat(all_preds, dim=1)
            loss = torch.stack(all_loss).mean()
            targets = torch.cat(all_targets, dim=1) 

        else:
            preds = self.model(batch)
            loss = self._compute_loss(preds, batch["probe_target"], batch)
            targets = batch["probe_target"]

        return {
            "loss": loss, 
            "preds": preds, 
            "targets": targets, 
            "filename":batch["filename"][0],
            "probe_offset": batch["probe_offset"][0],
            "grid_shape": batch["grid_shape"][0],
            "partial": batch["partial"][0],
            "time": time.time() - start_time + batch["load_time"][0],
        }
