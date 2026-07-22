#!/usr/bin/env python3
"""Run a bounded ELECTRAFI Lightning Trainer pilot on converted HCD charge files."""

from __future__ import annotations

import argparse
import copy
import importlib
import os
import sys
from datetime import timedelta
from pathlib import Path

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# NCCL collective timeout used as a *safety net* only. The real fix for the
# validation-epoch hang is the periodic barrier in ELECTRAFI.validation_step
# (see ELECTRAFI.val_sync_every); this only needs to cover one-off long tails
# (cold-cache first val epoch, checkpoint flush). See docs/ddp_validation_timeout.md.
_DDP_TIMEOUT_MIN = 15


def read_list(path: Path, limit: int) -> list[str]:
    if path.is_dir():
        files = [str(item) for item in sorted(path.glob("*.lz4"))]
    else:
        files = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if limit > 0:
        files = files[:limit]
    for item in files:
        if not Path(item).exists():
            raise FileNotFoundError(item)
    return files


def split_files(files: list[str], n_train: int, n_val: int, n_test: int) -> tuple[list[str], list[str], list[str]]:
    need = n_train + n_val + n_test
    if len(files) < need:
        raise ValueError(f"need {need} files, got {len(files)}")
    return files[:n_train], files[n_train : n_train + n_val], files[n_train + n_val : need]


def load_split_args(args: argparse.Namespace) -> tuple[list[str], list[str], list[str]]:
    if args.train_list:
        train_files = read_list(Path(args.train_list), args.train_size)
        val_files = read_list(Path(args.val_list), args.val_size) if args.val_list else []
        test_files = read_list(Path(args.test_list), args.test_size) if args.test_list else []
        return train_files, val_files, test_files

    total = args.train_size + args.val_size + args.test_size
    files = read_list(Path(args.sample_list), total)
    return split_files(files, args.train_size, args.val_size, args.test_size)


def filter_excluded_files(files: list[str], exclude_path: str) -> list[str]:
    if not exclude_path:
        return files
    path = Path(exclude_path)
    excluded = {
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    excluded_basenames = {Path(item).name for item in excluded}
    filtered = [
        item for item in files
        if item not in excluded and Path(item).name not in excluded_basenames
    ]
    print(f"excluded_train_files={len(files) - len(filtered)} exclude_file={path}")
    return filtered


def load_config(
    electrafi_root: Path,
    output_dir: Path,
    backbone_type: str = "escaip",
    hamgnn_backbone_config: str | None = None,
) -> dict:
    with open(electrafi_root / "hpc_conf.yaml", "r") as handle:
        config = yaml.safe_load(handle)
    with open(electrafi_root / "model" / "escaip" / "escaip_config.yaml", "r") as handle:
        escaip_config = yaml.safe_load(handle)

    backbone = copy.deepcopy(escaip_config["model"]["backbone"])
    backbone.update(
        {
            "max_neighbors": 250,
            "max_radius": 30.0,
            # HCD full training split peaks at 296 atoms; keep padding above the largest graph.
            "max_num_nodes_per_batch": 320,
            "use_compile": False,
            "use_padding": True,
            "use_pbc": True,
            "otf_graph": True,
        }
    )
    escaip_config["model"]["backbone"] = backbone

    # SB-n control: swap the EScAIP backbone for the shared HamGNN backbone.
    if backbone_type == "hamgnn":
        if not hamgnn_backbone_config:
            raise ValueError("--backbone-type hamgnn requires --hamgnn-backbone-config")
        with open(hamgnn_backbone_config, "r") as fh:
            ham_cfg = yaml.safe_load(fh)
        hamgnn_pre = (
            (ham_cfg.get("representation_nets") or {}).get("HamGNN_pre")
            or ham_cfg.get("HamGNN_pre")
            or ham_cfg
        )
        escaip_config["model"]["backbone"]["backbone_type"] = "hamgnn"
        escaip_config["model"]["backbone"]["hamgnn_pre"] = hamgnn_pre
        print(f"backbone_type=hamgnn hamgnn_pre_from={hamgnn_backbone_config}")

    output_dir.mkdir(parents=True, exist_ok=True)
    config.update(
        {
            "wandb": False,
            "log_cov_stats": False,
            "write_stage_timing_csv": False,
            "rotate_train": True,
            "rotate_val": False,
            "rotate_test": False,
            "rotate_train_center": "origin",
            "rotate_eval_center": "origin",
            "rotate_eval_deterministic": False,
            "pw_grid": [128, 128, 128],
            "pw_norm": "backward",
            "signed_weights": "tanh_softplus",
            "fft_set_dc_to_electrons": False,
            "train_sample_frac": 0,
            "val_sample_frac": 0,
            "test_sample_frac": 0,
            "data_split": "hcd",
            "debug": False,
            "electra_type": "single",
            "plot_gaus_pos": True,
            "pbc": True,
            "wrap": True,
            "cutoff": 30,
            "master_units": 2160,
            "gaus_per_electrons": 120,
            "negative_contributions": True,
            "loss_type": "normal",
            "optimizer": "muon_mix",
            "initial_lr": 1e-4,
            "final_lr": 1e-4,
            "lr_dec_every": 1,
            "lr_gamma": 0.98,
            "weight_decay": 0.0,
            "amsgrad": True,
            "fused": False,
            "save_memory": True,
            "dens_path": "",
            "hpc": False,
            "pred_dens_path_val": str(output_dir / "pred_dens" / "validation") + "/",
            "pred_dens_path_test": str(output_dir / "pred_dens" / "test") + "/",
            "density_delta_path_val": str(output_dir / "density_deltas" / "validation"),
            "density_delta_path_test": str(output_dir / "density_deltas" / "test"),
            "gaus_pos_path_val": str(output_dir / "gaussian_positions" / "validation") + "/",
            "gaus_pos_path_test": str(output_dir / "gaussian_positions" / "test") + "/",
            "gaus_pos_outlier_path": str(output_dir / "outliers"),
            "ood_eval": False,
            "ood_names": [],
            "ood_paths": [],
            "construct_test_cd": False,
            "construct_val_cd": False,
            "save_model": False,
            "visualize_every": 10**9,
            "model_dir": str(output_dir / "trained_models"),
            "escaip_config": escaip_config,
            "train_sample_frac": 0,
            "val_sample_frac": 0,
            "test_sample_frac": 0,
            "max_time": "06:20:00:00",
            "max_epochs": 1000,
            "eval_every": 1,
            "clip_grad": True,
            "gradient_clip_value": 0.5,
            "precision": "float",
            "seed": 505,
            "hpc": True,
        }
    )

    for key in [
        "pred_dens_path_val",
        "pred_dens_path_test",
        "density_delta_path_val",
        "density_delta_path_test",
        "gaus_pos_path_val",
        "gaus_pos_path_test",
        "gaus_pos_outlier_path",
        "model_dir",
    ]:
        Path(config[key]).mkdir(parents=True, exist_ok=True)
    return config


def apply_valence_overrides(path: Path | None) -> None:
    if path is None:
        return
    spec = path.read_text().strip()
    module_names = [
        "tools.atom_tools_mpfull",
        "tools.atom_tools_ecd",
        "tools.atom_tools_cubic",
        "tools.atom_tools_hcd",
    ]
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        symbol, value_text = item.split("=", 1)
        value = int(value_text)
        for module_name in module_names:
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError:
                continue
            module.valence_dict[symbol.strip()] = value
            options = set(module.VALENCE_OPTIONS.get(symbol.strip(), []))
            options.add(value)
            module.VALENCE_OPTIONS[symbol.strip()] = sorted(options)
    print(f"valence_overrides_applied file={path}")


def maybe_distributed_sampler(dataset, *, shuffle: bool):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return DistributedSampler(dataset, shuffle=shuffle, drop_last=False)
    return None


def normalize_visible_device_for_external_ddp() -> None:
    local_rank = os.environ.get("LOCAL_RANK")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    # Only remap for *external* DDP launchers (torchrun/mpirun set RANK).
    # Lightning internal DDP (subprocess) sets LOCAL_RANK but NOT RANK; in that case
    # let Lightning manage device assignment and keep a single shared KeOps cache
    # (the cache is pre-warmed by a single-process step before DDP launch).
    if local_rank is None or "," not in visible or os.environ.get("RANK") is None:
        return

    devices = [item.strip() for item in visible.split(",") if item.strip()]
    idx = int(local_rank)
    if idx >= len(devices):
        return
    original_visible = visible
    selected = devices[idx]
    os.environ["ELECTRAFI_ORIGINAL_CUDA_VISIBLE_DEVICES"] = original_visible
    os.environ["ELECTRAFI_ORIGINAL_LOCAL_RANK"] = local_rank
    os.environ["CUDA_VISIBLE_DEVICES"] = selected
    os.environ["LOCAL_RANK"] = "0"
    cache_root = os.environ.get("KEOPS_CACHE_FOLDER")
    if cache_root:
        rank = os.environ.get("RANK", local_rank)
        rank_cache = Path(cache_root) / f"rank_{rank}"
        rank_cache.mkdir(parents=True, exist_ok=True)
        os.environ["KEOPS_CACHE_FOLDER"] = str(rank_cache)
        uname = os.uname()
        build_dir = rank_cache / (
            f"Linux_{uname.nodename}_{uname.release}_"
            f"p{sys.version_info.major}.{sys.version_info.minor}.0_"
            f"CUDA_VISIBLE_DEVICES_{selected}"
        )
        build_dir.mkdir(parents=True, exist_ok=True)
    print(
        "normalized_visible_device_for_external_ddp "
        f"rank={os.environ.get('RANK', 'none')} "
        f"original_local_rank={local_rank} selected_cuda_visible_devices={selected}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-list", default="")
    parser.add_argument("--train-list", default="")
    parser.add_argument("--val-list", default="")
    parser.add_argument("--test-list", default="")
    parser.add_argument("--electrafi-root", default="third_party/ELECTRAFI")
    parser.add_argument("--output-dir", default="runs/electrafi_hcd_trainer_pilot")
    parser.add_argument("--valence-overrides-file", default="")
    parser.add_argument("--train-size", type=int, default=32)
    parser.add_argument("--val-size", type=int, default=4)
    parser.add_argument("--test-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=1)
    parser.add_argument("--max-time", default="")
    parser.add_argument("--limit-val-batches", type=float, default=2)
    parser.add_argument("--limit-test-batches", type=float, default=2)
    parser.add_argument("--num-sanity-val-steps", type=int, default=2)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--strategy", default="auto")
    parser.add_argument("--val-sync-every", type=int, default=20,
                        help="Periodic DDP barrier frequency during validation (batches); "
                             "bounds cross-rank skew to avoid epoch-end NCCL timeout. 0 disables.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--no-shuffle-train", action="store_true")
    parser.add_argument("--enable-checkpointing", action="store_true")
    parser.add_argument("--checkpoint-save-top-k", type=int, default=2)
    parser.add_argument("--checkpoint-every-n-epochs", type=int, default=1)
    parser.add_argument("--checkpoint-monitor", default="Validation Density Err %")
    parser.add_argument("--checkpoint-mode", default="min")
    parser.add_argument("--ckpt-path", default="", help="Resume from checkpoint (.ckpt path)")
    parser.add_argument("--override-initial-lr", type=float, default=0.0,
                        help="Override config initial_lr before optimizer construction.")
    parser.add_argument("--override-gradient-clip-value", type=float, default=0.0,
                        help="Override config gradient_clip_value before training.")
    parser.add_argument("--reset-optimizer-state-on-resume", action="store_true",
                        help="After Lightning restores a checkpoint, clear optimizer state and force LR from config.")
    parser.add_argument("--exclude-train-files", default="",
                        help="Text file with train files or basenames to exclude.")
    parser.add_argument("--skip-bad-train-batch-nmae", type=float, default=0.0,
                        help="DDP-synchronized skip threshold for train dens_error/NMAE; 0 disables.")
    parser.add_argument("--backbone-type", default="escaip", choices=["escaip", "hamgnn"],
                        help="Backbone used by the density head (hamgnn = SB-n control)")
    parser.add_argument("--hamgnn-backbone-config", default="",
                        help="YAML with a HamGNN_pre block (required when --backbone-type hamgnn)")
    args = parser.parse_args()
    normalize_visible_device_for_external_ddp()
    if not args.sample_list and not args.train_list:
        parser.error("either --sample-list or --train-list is required")

    electrafi_root = Path(args.electrafi_root).resolve()
    sys.path.insert(0, str(electrafi_root))

    from model.ELECTRAFI import ELECTRAFI
    from model.data_utils import DensityDataset, _dl_worker_init, collate_fn

    train_files, val_files, test_files = load_split_args(args)
    train_files = filter_excluded_files(train_files, args.exclude_train_files)
    config = load_config(
        electrafi_root,
        Path(args.output_dir),
        backbone_type=args.backbone_type,
        hamgnn_backbone_config=(args.hamgnn_backbone_config or None),
    )
    apply_valence_overrides(Path(args.valence_overrides_file) if args.valence_overrides_file else None)

    # Periodic validation rendezvous frequency consumed by ELECTRAFI.validation_step.
    if isinstance(config, dict):
        config["val_sync_every"] = int(args.val_sync_every)
        if args.override_initial_lr > 0:
            config["initial_lr"] = float(args.override_initial_lr)
            config["final_lr"] = float(args.override_initial_lr)
        if args.override_gradient_clip_value > 0:
            config["clip_grad"] = True
            config["gradient_clip_value"] = float(args.override_gradient_clip_value)
        if args.skip_bad_train_batch_nmae > 0:
            config["skip_bad_train_batch_nmae"] = float(args.skip_bad_train_batch_nmae)

    print(f"train_files={len(train_files)} val_files={len(val_files)} test_files={len(test_files)}")
    print(f"output_dir={Path(args.output_dir).resolve()}")

    L.seed_everything(505, workers=True)
    class DDPReadyELECTRAFI(ELECTRAFI):
        def log(self, name, value, *args, **kwargs):
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                kwargs.setdefault("sync_dist", True)
            return super().log(name, value, *args, **kwargs)

        def _loader(self, files: list[str], *, shuffle: bool, num_workers: int, persistent_workers: bool):
            dataset = DensityDataset(files, self.dens_path, self.config, None)
            sampler = maybe_distributed_sampler(dataset, shuffle=shuffle)
            kwargs = {}
            if num_workers > 0:
                kwargs["prefetch_factor"] = args.prefetch_factor
                kwargs["worker_init_fn"] = _dl_worker_init
            return DataLoader(
                dataset,
                batch_size=1,
                shuffle=(shuffle and sampler is None),
                sampler=sampler,
                collate_fn=collate_fn,
                pin_memory=True,
                num_workers=num_workers,
                persistent_workers=(persistent_workers and num_workers > 0),
                **kwargs,
            )

        def train_dataloader(self):
            return self._loader(
                self.train_files,
                shuffle=not args.no_shuffle_train,
                num_workers=args.num_workers,
                persistent_workers=args.persistent_workers,
            )

        def val_dataloader(self):
            return self._loader(
                self.validation_files,
                shuffle=False,
                num_workers=args.eval_num_workers,
                persistent_workers=False,
            )

        def test_dataloader(self):
            return self._loader(
                self.test_files,
                shuffle=False,
                num_workers=args.eval_num_workers,
                persistent_workers=False,
            )

    class ResetOptimizerStateOnResume(Callback):
        def on_train_start(self, trainer, pl_module):
            if not args.reset_optimizer_state_on_resume or not args.ckpt_path:
                return
            base_lr = float(pl_module.config["initial_lr"])
            for opt_idx, optimizer in enumerate(trainer.optimizers):
                optimizer.state.clear()
                lr = base_lr * 10.0 if (
                    pl_module.config.get("optimizer", "").lower() == "muon_mix" and opt_idx == 0
                ) else base_lr
                for group in optimizer.param_groups:
                    group["lr"] = lr
            if trainer.is_global_zero:
                lr_values = [
                    [group["lr"] for group in optimizer.param_groups]
                    for optimizer in trainer.optimizers
                ]
                print(
                    "reset_optimizer_state_on_resume=True "
                    f"ckpt_path={args.ckpt_path} initial_lr={base_lr} optimizer_lrs={lr_values}"
                )

    model = DDPReadyELECTRAFI(
        train_files=train_files,
        validation_files=val_files,
        test_files=test_files,
        model_handler=None,
        config=config,
    )
    strategy = args.strategy
    if args.devices > 1 and strategy == "auto":
        strategy = "ddp"
    # Replace the plain "ddp" string with an explicit DDPStrategy carrying a NCCL
    # collective-timeout safety net. The periodic barrier in validation_step is the
    # primary fix; this timeout is only a backstop for one-off long tails.
    if strategy == "ddp":
        strategy = DDPStrategy(timeout=timedelta(minutes=_DDP_TIMEOUT_MIN))

    # Loggers: CSVLogger always on, TensorBoardLogger when available
    _loggers = [CSVLogger(save_dir=args.output_dir, name="csv_logs", version="")]
    _loggers.append(TensorBoardLogger(save_dir=args.output_dir, name="tb_logs", version=""))
    print(f"loggers: CSVLogger -> {args.output_dir}/csv_logs,  TensorBoard -> {args.output_dir}/tb_logs")

    callbacks = []
    callbacks.append(ResetOptimizerStateOnResume())
    if args.enable_checkpointing:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(Path(args.output_dir) / "checkpoints"),
                filename="{epoch:03d}",
                auto_insert_metric_name=False,
                monitor=args.checkpoint_monitor if val_files else None,
                mode=args.checkpoint_mode,
                save_top_k=args.checkpoint_save_top_k if val_files else 0,
                save_last=True,
                every_n_epochs=args.checkpoint_every_n_epochs,
            )
        )
    max_time = args.max_time or None
    trainer = L.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=args.devices,
        strategy=strategy,
        logger=_loggers,
        callbacks=callbacks,
        enable_checkpointing=args.enable_checkpointing,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        max_time=max_time,
        limit_val_batches=args.limit_val_batches,
        limit_test_batches=args.limit_test_batches,
        num_sanity_val_steps=args.num_sanity_val_steps,
        check_val_every_n_epoch=1,
        log_every_n_steps=1,
        enable_progress_bar=False,
        enable_model_summary=True,
        use_distributed_sampler=False,
    )
    ckpt_path = args.ckpt_path if args.ckpt_path else None
    trainer.fit(model, ckpt_path=ckpt_path)
    if not args.skip_test:
        trainer.test(model, ckpt_path=None)
    print("trainer_pilot_completed")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("WANDB_MODE", "disabled")
    raise SystemExit(main())
