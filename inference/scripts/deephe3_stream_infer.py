#!/usr/bin/env python3
"""Run resumable, structure-streaming DeepH-E3 Hamiltonian inference.

The upstream evaluator retains every predicted Hamiltonian until the end of a
run.  This entry point loads the model once but writes each structure
immediately, which keeps host memory bounded for the HCD test set.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEEPHE3_ROOT = Path(
    os.environ.get("DEEPHE3_ROOT", REPO_ROOT / "models" / "deephe3_h_direct")
)
if str(DEEPHE3_ROOT) not in sys.path:
    sys.path.insert(0, str(DEEPHE3_ROOT))

from deephe3 import DeepHE3Kernel  # noqa: E402
from deephe3.data import build_graph_from_folder  # noqa: E402
from deephe3.graph import Collater  # noqa: E402
from deephe3.kernel import DatasetInfo  # noqa: E402


PROGRESS_FIELDS = [
    "material_id",
    "status",
    "atoms",
    "edges",
    "blocks",
    "inference_seconds",
    "total_seconds",
    "peak_gpu_mib",
    "error",
]


def load_ids(path: Path) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.read_text().splitlines():
        material_id = line.strip()
        if material_id and material_id not in seen:
            seen.add(material_id)
            ids.append(material_id)
    if not ids:
        raise ValueError(f"No structure IDs found in {path}")
    return ids


def valid_prediction(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with h5py.File(path, "r") as handle:
            return len(handle) > 0
    except OSError:
        return False


def check_basis(folder: Path, model_info: DatasetInfo) -> None:
    atomic_numbers = [int(value) for value in (folder / "element.dat").read_text().split()]
    orbital_types = [
        [int(value) for value in line.split()]
        for line in (folder / "orbital_types.dat").read_text().splitlines()
        if line.strip()
    ]
    if len(atomic_numbers) != len(orbital_types):
        raise ValueError(
            f"{folder.name}: {len(atomic_numbers)} atoms but {len(orbital_types)} orbital rows"
        )
    for atomic_number, orbital_type in zip(atomic_numbers, orbital_types):
        if atomic_number >= len(model_info.Z_to_index):
            raise ValueError(f"{folder.name}: element Z={atomic_number} is absent from the model")
        model_index = int(model_info.Z_to_index[atomic_number])
        if model_index < 0:
            raise ValueError(f"{folder.name}: element Z={atomic_number} is absent from the model")
        expected = list(model_info.orbital_types[model_index])
        if orbital_type != expected:
            raise ValueError(
                f"{folder.name}: Z={atomic_number} basis {orbital_type} != model basis {expected}"
            )


def append_progress(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROGRESS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def write_prediction(
    path: Path,
    hamiltonian: dict[str, torch.Tensor | np.ndarray],
    model_dir: Path,
    checkpoint: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    with h5py.File(temporary, "w") as handle:
        for key, value in hamiltonian.items():
            array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite values in predicted block {key}")
            handle.create_dataset(key, data=array)
        handle.attrs["model_dir"] = str(model_dir)
        handle.attrs["checkpoint_epoch"] = int(checkpoint["epoch"])
        handle.attrs["checkpoint_val_loss"] = float(checkpoint["val_loss"])
    os.replace(temporary, path)

    info_path = path.parent / "info.json"
    info_temporary = info_path.with_suffix(".json.tmp")
    info_temporary.write_text(
        json.dumps(
            {
                "isspinful": False,
                "model_dir": str(model_dir),
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "checkpoint_val_loss": float(checkpoint["val_loss"]),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    os.replace(info_temporary, info_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--progress-csv", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    ids = load_ids(args.ids_file)
    model_dir = args.model_dir.resolve()
    checkpoint_path = (args.checkpoint or (model_dir / "best_model.pkl")).resolve()
    src_dir = model_dir / "src"
    train_config = src_dir / "train.ini"
    for path in (checkpoint_path, train_config, src_dir / "dataset_info.json"):
        if not path.exists():
            raise FileNotFoundError(path)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA inference requested but torch.cuda.is_available() is false")

    kernel = DeepHE3Kernel()
    kernel.load_config(train_config_path=str(train_config))
    torch.set_default_dtype(kernel.train_config.torch_dtype)
    model_info = DatasetInfo.from_json(str(src_dir))
    kernel.dataset_info = model_info
    kernel.config_set_target()
    constructor = kernel.register_constructor(device=device)
    net = kernel.load_model(str(src_dir), device=device)

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_meta = {
        "epoch": int(checkpoint["epoch"]),
        "val_loss": float(checkpoint["val_loss"]),
    }
    net.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    gc.collect()
    net.eval()
    collate = Collater()

    print(
        json.dumps(
            {
                "event": "model_loaded",
                "model_dir": str(model_dir),
                "checkpoint": str(checkpoint_path),
                **checkpoint_meta,
                "device": str(device),
                "samples": len(ids),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    completed = 0
    skipped = 0
    errors = 0
    for index, material_id in enumerate(ids, start=1):
        prediction_path = args.out_dir / material_id / "hamiltonians_pred.h5"
        if not args.overwrite and valid_prediction(prediction_path):
            skipped += 1
            print(f"[{index}/{len(ids)}] {material_id}: skip existing", flush=True)
            continue

        sample_start = time.perf_counter()
        row: dict[str, object] = {
            "material_id": material_id,
            "status": "error",
            "atoms": "",
            "edges": "",
            "blocks": "",
            "inference_seconds": "",
            "total_seconds": "",
            "peak_gpu_mib": "",
            "error": "",
        }
        try:
            folder = args.processed_root / material_id
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            check_basis(folder, model_info)
            data = build_graph_from_folder(
                str(folder),
                radius=-1,
                max_num_nbr=0,
                edge_Aij=True,
                default_dtype_torch=kernel.train_config.torch_dtype,
                target_file_name="overlaps.h5",
                inference=True,
                only_ij=False,
            )
            data.x = model_info.remap_atomic_numbers(data.x)
            node_attr = data.x.clone()
            edge_index = data.edge_index.clone()
            edge_key = data.edge_key.clone()
            row["atoms"] = int(data.x.numel())
            row["edges"] = int(data.edge_index.shape[1])

            batch = collate([data])
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            inference_start = time.perf_counter()
            with torch.inference_mode():
                output, output_edge = net(batch.to(device=device))
                h_pred = constructor.get_H(output_edge).cpu()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds = time.perf_counter() - inference_start

            hamiltonian = kernel.update_hopping(
                {}, h_pred, node_attr, edge_index, edge_key, debug=False
            )
            write_prediction(prediction_path, hamiltonian, model_dir, checkpoint_meta)

            row.update(
                status="ok",
                blocks=len(hamiltonian),
                inference_seconds=f"{inference_seconds:.6f}",
                total_seconds=f"{time.perf_counter() - sample_start:.6f}",
                peak_gpu_mib=(
                    f"{torch.cuda.max_memory_allocated(device) / 1024**2:.3f}"
                    if device.type == "cuda"
                    else ""
                ),
            )
            completed += 1
            print(
                f"[{index}/{len(ids)}] {material_id}: ok atoms={row['atoms']} "
                f"edges={row['edges']} blocks={row['blocks']} infer={inference_seconds:.3f}s",
                flush=True,
            )
            del output, output_edge, h_pred, hamiltonian, batch, data
        except Exception as exc:  # noqa: BLE001
            errors += 1
            row["total_seconds"] = f"{time.perf_counter() - sample_start:.6f}"
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(
                f"[{index}/{len(ids)}] {material_id}: ERROR {row['error']}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if not args.continue_on_error:
                append_progress(args.progress_csv, row)
                raise
        append_progress(args.progress_csv, row)

    summary = {
        "event": "finished",
        "samples": len(ids),
        "completed": completed,
        "skipped": skipped,
        "errors": errors,
    }
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
