#!/usr/bin/env python3
"""Per-structure GPU inference time of a Charge3Net-E3 density checkpoint in one harness (inference_records/charge3net_dcd_retime140.csv).

The time is the unchanged Trainer._test_step `time` (data loading incl. probe-graph construction + forward), summed over
probe chunks; 2,500 probes per forward batch, batch 1, one H100 per process, three warm-up passes; nothing is written but
timings. The paper run was stopped after 140 complete crystals of the residual model, which suffice for the check printed
by collect_inference_time.py.

    python time_density.py ARM_ROOT STEP RANK NRANK INPUT_DIR OUT_CSV
ARM_ROOT: arm directory (inference.yaml, checkpoint/checkpoint.pt, source/code, provenance.json, selection.csv, grid_counts.csv)
INPUT_DIR: staged per-structure inputs <material_id>.pkl (structure and grid; target values are not used by the model)
"""
import csv, hashlib, json, os, sys, time
from pathlib import Path

arm, step, rank, nrank, inp, out = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])
sys.path.insert(0, str(arm / 'source/code'))
import numpy as np, torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from src.trainer import Trainer
from src.charge3net.data.collate import collate_list_of_dicts

torch.cuda.set_device(0); torch.set_num_threads(1)
rows = list(csv.DictReader(open(arm / 'selection.csv')))
mids = [r['material_id'] for r in rows]
assert len(mids) == 1992
counts = {}
for r in csv.DictReader(open(arm / 'grid_counts.csv')):
    counts[Path(r['id']).stem] = int(r['Count'])
work = out.parent / f'inputs_{arm.name}'; work.mkdir(parents=True, exist_ok=True)
samples = work / 'samples.txt'; split = work / 'split.json'; grid = work / 'grid_counts.csv'
if rank == 0 and not grid.exists():
    samples.write_text(''.join(f'{inp}/{m}.pkl\n' for m in mids))
    split.write_text(json.dumps({'train': [], 'validation': [], 'test': list(range(len(mids)))}))
    with open(grid, 'w') as f:
        f.write('id,Count\n' + ''.join(f'{inp}/{m}.pkl,{counts[m]}\n' for m in mids))
while not grid.exists(): time.sleep(2)
time.sleep(3)

cfg = OmegaConf.load(arm / 'inference.yaml'); OmegaConf.resolve(cfg)
cfg.data.data_root = str(samples); cfg.data.split_file = str(split); cfg.data.grid_size_file = str(grid)
cfg.data.charge_norm_file = None; cfg.data.max_grid_construction_size = 5000000
prov = json.loads((arm / 'provenance.json').read_text())
ck = arm / 'checkpoint/checkpoint.pt'
assert hashlib.sha256(ck.read_bytes()).hexdigest() == prov['checkpoint_sha256']
state = torch.load(ck, map_location='cpu'); assert state['step'] == step
model = instantiate(cfg.model.model); model.load_state_dict(state['model'], strict=True); del state
model = model.to('cuda:0').eval()
class Local(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.module = m
    def forward(self, b): return self.module(b)
engine = Trainer.__new__(Trainer); engine.local_rank = 0; engine.model = Local(model).eval(); engine.step = step
engine.criterion = instantiate(cfg.model.criterion)
ds = instantiate(cfg.data).test_set
mine = [i for i in range(len(ds)) if int(ds.dataset_indices[i]) % nrank == rank]
lim = int(os.environ.get('TIME_LIMIT_STRUCTURES', '0'))
if lim: mine = [i for i in mine if int(ds.dataset_indices[i]) < lim * nrank]
def run(i):
    torch.cuda.synchronize(); t0 = time.time()
    b = collate_list_of_dicts([ds[i]], pin_memory=False)
    with torch.no_grad(): p = engine._test_step(b, max_predict_batch_probes=2500)
    torch.cuda.synchronize(); wall = time.time() - t0
    assert torch.isfinite(p['preds']).all()
    return p, wall
for _ in range(3): run(mine[0])  # warm-up: CUDA context and TorchScript profiling runs; not recorded
new = not out.exists()
with open(out, 'a', newline='') as f:
    w = csv.writer(f)
    if new: w.writerow(['material_id', 'probe_offset', 'num_probes', 'trainer_time_s', 'wall_s', 'gpu'])
    for k, i in enumerate(mine):
        p, wall = run(i)
        w.writerow([mids[int(ds.dataset_indices[i])], int(ds.probe_offsets[i]), p['preds'].numel(), f"{float(p['time']):.4f}", f'{wall:.4f}', torch.cuda.get_device_name(0)])
        if k % 20 == 0: f.flush(); print('progress', rank, k, len(mine), flush=True)
        del p; torch.cuda.empty_cache()
print('DONE', rank, len(mine), flush=True)
