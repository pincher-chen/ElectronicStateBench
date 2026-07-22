"""
/*
 * @Author: Yang Zhong 
 * @Date: 2021-10-09 13:46:53 
 * @Last Modified by: Yang Zhong
 * @Last Modified time: 2021-10-29 21:09:02
 */
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn import functional as F
import pytorch_lightning as pl
from typing import List, Dict, Union, Callable, Optional, Any

from ..utils.visualization import scatter_plot

try:
    # Optional density-matrix physical-constraint penalties (third_party/hamgnn_dm).
    from hamgnn_dm import DMConstraintConfig, dm_constraint_loss
except Exception:  # pragma: no cover - package is optional
    DMConstraintConfig = None
    dm_constraint_loss = None


class Model(pl.LightningModule):
    """
    A PyTorch Lightning module for scientific machine learning models.
    
    This class implements a modular architecture with representation and output components,
    handles training, validation, and testing with customizable losses and metrics, and
    supports gradient-based computations.
    
    Parameters
    ----------
    representation : nn.Module
        Neural network module that computes feature representations from input data
    output : nn.Module
        Neural network module that transforms representations into predictions
    losses : List[Dict]
        List of dictionaries defining loss functions, their targets, predictions, and weights
    validation_metrics : List[Dict]
        List of dictionaries defining metrics to track during validation
    lr : float, default=1e-3
        Initial learning rate for optimizer
    lr_decay : float, default=0.1
        Factor by which learning rate is reduced on plateau
    lr_patience : int, default=100
        Number of epochs with no improvement after which learning rate is reduced
    lr_monitor : str, default="training/total_loss"
        Metric to monitor for learning rate scheduling
    epsilon : float, default=1e-8
        Small constant for numerical stability in optimizer
    beta1 : float, default=0.99
        Exponential decay rate for first moment estimates in Adam optimizer
    beta2 : float, default=0.999
        Exponential decay rate for second moment estimates in Adam optimizer
    amsgrad : bool, default=True
        Whether to use AMSGrad variant of Adam optimizer
    max_points_to_scatter : int, default=100000
        Maximum number of points to include in scatter plots
    post_processing : callable, optional
        Function for calculating additional physical quantities that may require gradient backpropagation
    """

    def __init__(
            self,
            representation: nn.Module,
            output: nn.Module,
            losses: List[Dict],
            validation_metrics: List[Dict],
            lr: float = 1e-3,
            lr_decay: float = 0.1,
            lr_patience: int = 100,
            lr_monitor: str = "training/total_loss",
            epsilon: float = 1e-8,
            beta1: float = 0.99,
            beta2: float = 0.999,
            amsgrad: bool = True,
            max_points_to_scatter: int = 100000,
            post_processing: Optional[Callable] = None,
            dm_constraints: Optional[Any] = None,
            dm_prediction_key: str = "hamiltonian",
            dm_overlap_key: str = "overlap",
            dm_nao_max: int = 40,
            matrix_focus_loss: Optional[Any] = None,
            val_sync_every: int = 20,
    ):
        super().__init__()
        self.representation = representation
        self.output_module = output
        self.losses = losses
        self.metrics = validation_metrics

        # Optional DM physical-constraint penalties (Hermiticity / Tr(PS)=Ne / idempotency).
        self.dm_constraints = dm_constraints
        self.dm_prediction_key = dm_prediction_key
        self.dm_overlap_key = dm_overlap_key
        self.dm_nao_max = int(dm_nao_max)
        self.matrix_focus_loss = matrix_focus_loss
        
        # Optimizer parameters
        self.lr = lr
        self.lr_decay = lr_decay
        self.lr_patience = lr_patience
        self.lr_monitor = lr_monitor
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2
        self.amsgrad = amsgrad
        
        # Visualization parameters
        self.max_points_to_scatter = max_points_to_scatter

        # Periodic DDP rendezvous frequency during validation (in batches).
        # Validation has no per-step gradient AllReduce, so per-rank IO/compute
        # skew accumulates across the whole epoch and lands entirely on the
        # epoch-end metric collective -> NCCL watchdog timeout. A lightweight
        # barrier every `val_sync_every` batches caps the accumulated skew to a
        # single window. 0 disables it; no-op on single-GPU runs.
        self.val_sync_every = int(val_sync_every)
        
        # Post-processing for gradient-dependent physical quantities
        self.post_processing = post_processing
        
        # Track if derivatives are required
        self.requires_derivatives = self.output_module.derivative

    def calculate_loss(self, batch: Dict[str, torch.Tensor], 
                       predictions: Dict[str, torch.Tensor], 
                       mode: str) -> torch.Tensor:
        """
        Calculate the total loss by summing weighted individual loss components.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('training', 'validation', or 'test')
            
        Returns
        -------
        torch.Tensor
            Total weighted loss
        """
        total_loss = torch.tensor(0.0, device=self.device)
        
        for loss_dict in self.losses:
            loss_fn = loss_dict["metric"]
            
            if "target" in loss_dict:
                prediction = predictions[loss_dict["prediction"]]
                target = batch[loss_dict["target"]]
                component_loss = loss_fn(prediction, target)
                
                # Apply sparsity correction if available and applicable
                if ('sparsity_ratio' in predictions and 
                    loss_dict["prediction"].lower() in ['hamiltonian', 'hamiltonian_real', 'hamiltonian_imag']):
                    sparsity_ratio = predictions['sparsity_ratio']
                    component_loss = component_loss * sparsity_ratio
            else:
                component_loss = loss_fn(predictions[loss_dict["prediction"]])
                
            # Weight and add the loss component
            total_loss += loss_dict["loss_weight"] * component_loss
            
            # Log the individual loss component
            loss_name = getattr(loss_fn, "name", type(loss_fn).__name__.split(".")[-1])
            self.log(
                f"{mode}/{loss_name}_{loss_dict['prediction']}",
                component_loss,
                on_step=False,
                on_epoch=True,
            )

        # Optional density-matrix physical constraints.
        total_loss = total_loss + self._dm_constraint_loss(batch, predictions, mode)
        total_loss = total_loss + self._matrix_focus_loss(batch, predictions, mode)

        return total_loss

    def _cfg_value(self, cfg: Any, name: str, default: Any = None) -> Any:
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(name, default)
        return getattr(cfg, name, default)

    def _matrix_focus_loss(self, batch, predictions, mode: str) -> torch.Tensor:
        """Extra target-aware matrix loss on SCF-sensitive entries.

        The global matrix MAE is dominated by many zero/small entries. For H/DM
        initialization, onsite blocks, onsite diagonals, and large target
        matrix elements are more predictive of ABACUS behavior.
        """
        cfg = self.matrix_focus_loss
        if not bool(self._cfg_value(cfg, "enabled", False)):
            return torch.zeros((), device=self.device)

        prediction_key = str(self._cfg_value(cfg, "prediction", "hamiltonian"))
        target_key = str(self._cfg_value(cfg, "target", "hamiltonian"))
        pred = predictions.get(prediction_key)
        target = batch[target_key] if target_key in batch else getattr(batch, target_key, None)
        if pred is None or target is None:
            return torch.zeros((), device=self.device)

        z = getattr(batch, "z", None)
        n_onsite = int(z.shape[0]) if z is not None else int(getattr(batch, "num_nodes", 0))
        num_graphs = int(getattr(batch, "num_graphs", 1) or 1)
        if num_graphs != 1 or n_onsite <= 0 or pred.shape[0] < n_onsite:
            return torch.zeros((), device=self.device)

        nao_max = int(self._cfg_value(cfg, "nao_max", self.dm_nao_max))
        total = torch.zeros((), device=self.device, dtype=pred.dtype)
        pred_blocks = pred.reshape(-1, nao_max, nao_max)
        target_blocks = target.reshape(-1, nao_max, nao_max)
        onsite_pred = pred_blocks[:n_onsite]
        onsite_target = target_blocks[:n_onsite]

        onsite_weight = float(self._cfg_value(cfg, "onsite", 0.0))
        if onsite_weight > 0:
            onsite = (onsite_pred - onsite_target).abs().mean()
            self.log(f"{mode}/matrix_focus_onsite_mae", onsite.detach(), on_step=False, on_epoch=True)
            total = total + onsite_weight * onsite

        diag_weight = float(self._cfg_value(cfg, "onsite_diag", 0.0))
        if diag_weight > 0:
            diag = (
                onsite_pred.diagonal(dim1=-2, dim2=-1)
                - onsite_target.diagonal(dim1=-2, dim2=-1)
            ).abs().mean()
            self.log(f"{mode}/matrix_focus_onsite_diag_mae", diag.detach(), on_step=False, on_epoch=True)
            total = total + diag_weight * diag

        large_weight = float(self._cfg_value(cfg, "large_abs", 0.0))
        if large_weight > 0:
            target_abs = target.abs()
            nonzero = target_abs[target_abs > 1e-12]
            scale = nonzero.mean().clamp_min(1e-12) if nonzero.numel() else target_abs.new_tensor(1.0)
            cap = float(self._cfg_value(cfg, "large_abs_cap", 10.0))
            weights = (target_abs / scale).clamp(max=cap)
            large = ((pred - target).abs() * weights).mean()
            self.log(f"{mode}/matrix_focus_large_abs_mae", large.detach(), on_step=False, on_epoch=True)
            total = total + large_weight * large

        if total.requires_grad:
            self.log(f"{mode}/matrix_focus_total", total.detach(), on_step=False, on_epoch=True)
        return total

    def _dm_constraint_loss(self, batch, predictions, mode: str) -> torch.Tensor:
        """Add DM physical-constraint penalties (Hermitian / trace / idempotency).

        Assumes the prediction is laid out as [onsite(n_atoms); offsite(n_edges)]
        per graph (HamGNN graph-cache convention). Implemented for batch_size=1,
        which is the standard HamGNN/SB setting; skipped otherwise.
        """
        zero = torch.zeros((), device=self.device)
        cfg = self.dm_constraints
        if cfg is None or dm_constraint_loss is None or not getattr(cfg, "any_active", lambda: False)():
            return zero
        pred = predictions.get(self.dm_prediction_key)
        overlap = batch[self.dm_overlap_key] if self.dm_overlap_key in batch else getattr(batch, self.dm_overlap_key, None)
        target = batch[self.dm_prediction_key] if self.dm_prediction_key in batch else getattr(batch, self.dm_prediction_key, None)
        if pred is None or overlap is None:
            return zero

        # n_onsite = number of atoms. Robust for batch_size=1.
        z = getattr(batch, "z", None)
        n_onsite = int(z.shape[0]) if z is not None else int(getattr(batch, "num_nodes", 0))
        num_graphs = int(getattr(batch, "num_graphs", 1) or 1)
        if num_graphs != 1:
            # Onsite blocks are not contiguous at the front when graphs are batched.
            return zero
        if n_onsite <= 0 or pred.shape[0] < n_onsite:
            return zero

        ne = batch["n_electrons"] if self.dm_overlap_key and "n_electrons" in batch else getattr(batch, "n_electrons", None)
        total, terms = dm_constraint_loss(
            pred,
            overlap,
            n_onsite,
            self.dm_nao_max,
            cfg,
            n_electrons=ne,
            packed_target=target,
        )
        for name, value in terms.items():
            self.log(f"{mode}/{name}", value, on_step=False, on_epoch=True)
        if isinstance(total, torch.Tensor) and total.requires_grad:
            self.log(f"{mode}/dm_constraint_total", total.detach(), on_step=False, on_epoch=True)
        return total

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Perform a single training step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing training data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        torch.Tensor
            Training loss for this step
        """
        self._enable_position_gradients(batch)
        predictions = self(batch)
        loss = self.calculate_loss(batch, predictions, 'training')
        self.log("training/total_loss", loss, on_step=True, on_epoch=True, prog_bar=False)
        return loss

    def _val_rendezvous(self, batch_idx: int) -> None:
        """Periodic DDP barrier during the validation loop.

        Validation has no per-step gradient AllReduce to keep ranks in lockstep,
        so per-rank dataloader/compute skew accumulates over the whole val epoch
        and lands entirely on the single epoch-end metric collective, tripping
        the NCCL watchdog (default 10 min). Inserting a lightweight barrier every
        ``self.val_sync_every`` batches bounds the accumulated skew to one window.

        No-op when sync is disabled, distributed is not initialised, or there is
        only a single rank, so the same code path is safe on single-GPU runs.
        """
        every = self.val_sync_every
        if every <= 0:
            return
        if not (dist.is_available() and dist.is_initialized()):
            return
        if dist.get_world_size() <= 1:
            return
        if (batch_idx + 1) % every != 0:
            return
        # NCCL barriers want an explicit device to avoid binding to the wrong GPU;
        # fall back to a plain barrier for gloo or older torch builds.
        try:
            if dist.get_backend() == "nccl" and torch.cuda.is_available():
                dist.barrier(device_ids=[torch.cuda.current_device()])
            else:
                dist.barrier()
        except TypeError:
            dist.barrier()

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        """
        Perform a single validation step.

        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing validation data
        batch_idx : int
            Index of the current batch

        Notes
        -----
        Unlike ``test_step`` this deliberately does NOT accumulate per-batch
        predictions/targets. Accumulating full Hamiltonian matrices via
        ``.detach().cpu().numpy()`` every batch is a blocking GPU->CPU copy whose
        cost scales with each rank's edge count; across a whole DDP val epoch it
        is the dominant source of rank skew (and a host-memory blowup) feeding the
        epoch-end collective timeout. The scatter plot it fed is a training-time
        nicety only; ``test_step``/``test_epoch_end`` still produce it.
        """
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(self.requires_derivatives)
        
        self._enable_position_gradients(batch)
        predictions = self(batch)
        
        val_loss = self.calculate_loss(batch, predictions, 'validation')
        self.log("validation/total_loss", val_loss, on_step=False, on_epoch=True, prog_bar=False)
        self.log_metrics(batch, predictions, 'validation')

        # Periodic cross-rank rendezvous to cap accumulated validation skew.
        self._val_rendezvous(batch_idx)
        return None

    def validation_epoch_end(self, validation_step_outputs: List) -> None:
        """
        Validation epoch end hook.

        Intentionally a no-op: validation no longer accumulates per-batch
        predictions/targets (see ``validation_step``), so there is nothing to
        plot here. Epoch-level metrics are still aggregated by Lightning from the
        ``self.log(..., on_epoch=True)`` calls in ``validation_step``.
        """
        return None

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict:
        """
        Perform a single test step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing test data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        Dict
            Dictionary containing predictions, targets, and processed values
        """
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(self.requires_derivatives)
        
        self._enable_position_gradients(batch)
        
        processed_values = None
        if self.post_processing is not None:
            predictions = self.post_processing(batch)
            post_processing_name = type(self.post_processing).__name__.split(".")[-1].lower()
            
            if post_processing_name == 'epc_output':
                processed_values = {'epc_mat': predictions['epc_mat'].detach().cpu().numpy()}
            else:
                raise NotImplementedError(f"Post-processing type {post_processing_name} not implemented")
        else:
            predictions = self(batch)
        
        test_loss = self.calculate_loss(batch, predictions, 'test')
        self.log("test/total_loss", test_loss, on_step=False, on_epoch=True)
        self.log_metrics(batch, predictions, "test")
        
        # Collect outputs for epoch-end processing
        outputs_pred, outputs_target = {}, {}
        for loss_dict in self.losses:
            if "target" in loss_dict:
                outputs_pred[loss_dict["prediction"]] = predictions[loss_dict["prediction"]].detach().cpu().numpy()  
                outputs_target[loss_dict["target"]] = batch[loss_dict["target"]].detach().cpu().numpy()
                
        return {
            'pred': outputs_pred, 
            'target': outputs_target, 
            'processed_values': processed_values
        }

    def test_epoch_end(self, test_step_outputs: List[Dict]) -> None:
        """
        Process and log test results at the end of testing.
        
        Parameters
        ----------
        test_step_outputs : List[Dict]
            List of outputs from all test steps
        """
        # Create output directory if it doesn't exist.
        # When multiple loggers are attached (e.g. TensorBoard + CSV), trainer.logger
        # is a LoggerCollection without a `log_dir`; resolve it from the first logger
        # that exposes one (preferring TensorBoard).
        _logger = self.trainer.logger
        log_dir = getattr(_logger, "log_dir", None)
        if log_dir is None:
            _candidates = getattr(_logger, "_logger_iterable", None) or \
                (_logger if isinstance(_logger, (list, tuple)) else [_logger])
            log_dir = next(
                (ld for ld in (getattr(lg, "log_dir", None) for lg in _candidates) if ld),
                None,
            )
        if log_dir is None:
            log_dir = os.path.join(os.getcwd(), "test_outputs")
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        # Save predictions and targets
        self._save_predictions_and_targets(test_step_outputs, log_dir)
        
        # Generate and log scatter plots
        self._plot_prediction_vs_target(test_step_outputs, mode='test')
        
        # Save post-processed values if available
        if self.post_processing is not None:
            post_processing_name = type(self.post_processing).__name__.split(".")[-1].lower()
            
            if post_processing_name == 'epc_output':
                processed_values = np.concatenate([
                    out['processed_values']["epc_mat"] for out in test_step_outputs if out['processed_values'] is not None
                ])
                np.save(os.path.join(log_dir, 'processed_values_epc_mat.npy'), processed_values)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data
            
        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing model predictions
        """
        self._enable_position_gradients(batch)
        representation = self.representation(batch)
        predictions = self.output_module(batch, representation)
        return predictions

    def log_metrics(self, batch: Dict[str, torch.Tensor], 
                   predictions: Dict[str, torch.Tensor], 
                   mode: str) -> None:
        """
        Log evaluation metrics for the current batch.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('validation' or 'test')
        """
        for metric_dict in self.metrics:
            metric_fn = metric_dict["metric"]
            
            if "target" in metric_dict:
                prediction = predictions[metric_dict["prediction"]]
                target = batch[metric_dict["target"]]
                metric_value = metric_fn(prediction, target).detach().item()
            else:
                metric_value = metric_fn(predictions[metric_dict["prediction"]]).detach().item()
                
            # Get metric name
            metric_name = getattr(metric_fn, "name", type(metric_fn).__name__.split(".")[-1])
            
            # Log the metric
            self.log(
                f"{mode}/{metric_name}_{metric_dict['prediction']}",
                metric_value,
                on_step=False,
                on_epoch=True,
            )

    def configure_optimizers(self) -> Dict:
        """
        Configure optimizers and learning rate schedulers.
        
        Returns
        -------
        Dict
            Configuration dictionary for PyTorch Lightning
        """
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.lr,
            eps=self.epsilon,
            betas=(self.beta1, self.beta2),
            weight_decay=0.0,
            amsgrad=self.amsgrad
        )
        
        scheduler = {
            "scheduler": optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=self.lr_decay,
                patience=self.lr_patience,
                threshold=1e-6,
                cooldown=self.lr_patience // 2,
                min_lr=1e-6,
            ),
            "monitor": self.lr_monitor,
            "interval": "epoch",
            "frequency": 1,
            "strict": True,
        }
        
        return [optimizer], [scheduler]

    def _enable_position_gradients(self, batch: Dict[str, torch.Tensor]) -> None:
        """
        Enable gradients for position vectors if derivatives are required.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data including position vectors
        """
        if self.requires_derivatives and hasattr(batch, 'pos'):
            batch.pos.requires_grad_()

    def _prepare_data_for_scatter_plot(self, pred: np.ndarray, target: np.ndarray) -> tuple:
        """
        Prepare complex data for scatter plotting and handle subsampling.
        
        Parameters
        ----------
        pred : np.ndarray
            Array of prediction values
        target : np.ndarray
            Array of target values
            
        Returns
        -------
        tuple
            Processed prediction and target arrays ready for scatter plotting
        """
        # Handle complex data
        if (pred.dtype == np.complex64) and (target.dtype == np.complex64):
            # Check if we need absolute values or real/imag components
            for loss_dict in self.losses:
                if hasattr(loss_dict.get('metric', None), 'name'):
                    lossname = loss_dict['metric'].name
                elif loss_dict.get('metric', None) is not None:
                    lossname = type(loss_dict['metric']).__name__.split(".")[-1]
                else:
                    lossname = ""
                    
                if lossname.lower() == 'abs_mae':
                    pred = np.absolute(pred)
                    target = np.absolute(target)
                    break
            else:
                # Default handling for complex numbers
                pred = np.concatenate([pred.real, pred.imag], axis=-1)
                target = np.concatenate([target.real, target.imag], axis=-1)
        
        # Subsample if too many points
        if pred.size > self.max_points_to_scatter:
            random_state = np.random.RandomState(seed=42)
            perm = random_state.permutation(np.arange(pred.size))
            pred = pred.reshape(-1)[perm[:self.max_points_to_scatter]]
            target = target.reshape(-1)[perm[:self.max_points_to_scatter]]
            
        return pred.reshape(-1), target.reshape(-1)

    def _plot_prediction_vs_target(self, step_outputs: List[Dict], mode: str) -> None:
        """
        Create and log scatter plots comparing predictions to targets.
        
        Parameters
        ----------
        step_outputs : List[Dict]
            List of outputs from validation or test steps
        mode : str
            Current mode ('validation' or 'test')
        """
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                # Skip if this prediction or target isn't in the outputs
                if not all(pred_key in out['pred'] and target_key in out['target'] for out in step_outputs):
                    continue
                
                # Concatenate predictions and targets from all batches
                pred = np.concatenate([out['pred'][pred_key] for out in step_outputs])
                target = np.concatenate([out['target'][target_key] for out in step_outputs])
                
                # Prepare data for plotting
                plot_pred, plot_target = self._prepare_data_for_scatter_plot(pred, target)
                
                # Create and log the scatter plot
                figure = scatter_plot(plot_pred, plot_target)
                figname = f'PredVSTarget_{pred_key}'
                # Support both single logger and LoggerCollection (list of loggers)
                _exps = self.logger.experiment
                _tb_exp = next(
                    (e for e in (_exps if isinstance(_exps, (list, tuple)) else [_exps])
                     if hasattr(e, 'add_figure')),
                    None
                )
                if _tb_exp is not None:
                    _tb_exp.add_figure(
                        f'{mode}/{figname}', figure, global_step=self.global_step
                    )

    def _save_predictions_and_targets(self, test_outputs: List[Dict], log_dir: str) -> None:
        """
        Save prediction and target arrays to disk.
        
        Parameters
        ----------
        test_outputs : List[Dict]
            List of outputs from test steps
        log_dir : str
            Directory to save the arrays
        """
        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key = loss_dict["prediction"]
                target_key = loss_dict["target"]
                
                # Skip if this prediction or target isn't in the outputs
                if not all(pred_key in out['pred'] and target_key in out['target'] for out in test_outputs):
                    continue
                
                # Concatenate predictions and targets from all batches
                pred = np.concatenate([out['pred'][pred_key] for out in test_outputs])
                target = np.concatenate([out['target'][target_key] for out in test_outputs])
                
                # Save to disk
                np.save(os.path.join(log_dir, f'prediction_{pred_key}.npy'), pred)
                np.save(os.path.join(log_dir, f'target_{target_key}.npy'), target)
