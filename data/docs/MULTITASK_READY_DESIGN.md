# 多任务全量 ready-to-use 数据设计

日期：2026-07-22

## 决策

为未来同时预测哈密顿量 `H`、电子电荷密度 `rho` 和密度矩阵
`DM` 的多任务模型，保存一份 43,851 样本完全对齐的中间层：

1. `operators_npz/`：从 hn29 `matrix_dm_fixed` 中只拷贝结构、基组、
   对称化 `rh.npz`、`rs.npz` 和 `rdm.npz`。
2. `charge3net_cubes/`：拷贝 hn26 由 ABACUS 双精度 binary restart
   `rho(G)` 重建的 43,851 个实空间 cube。
3. 共用一份 split、样本 manifest 和质量 mask，不在任务之间复制
   结构或样本划分。

这个方案不绑定尚未开发的模型，但可以直接复用当前最可能的两条
代码路线：HamGNN 的 graph builder 直接读取 `rh/rs/rdm.npz` 和结构文件，
Charge3Net 直接读取 cube 列表。

## 对齐与容量

| 层 | 样本数 | 字节 | 十进制容量 | TiB |
|---|---:|---:|---:|---:|
| H/S/DM + structure/basis NPZ | 43,851 | 1,657,289,901,448 | 1.657 TB | 1.507 |
| restart-derived Charge3Net cubes | 43,851 | 1,249,570,574,321 | 1.250 TB | 1.136 |
| 合计 | 43,851 | 2,906,860,475,769 | 2.907 TB | 2.644 |

hn29 算符层和 hn26 cube 层的 material ID 集合已逐项比较，差集为 0。
共享存储当前可用空间约 550 TB，该方案没有容量风险。

## 为什么不整体保存 `matrix_dm_fixed`

`matrix_dm_fixed` 的逻辑容量是 3.575 TB。其中 H/S/DM 同时以 NPZ 和 HDF5
两套完整表示存在，三个 HDF5 文件组合计 1.918 TB。它们不是新的
科学目标，且可由 NPZ 无损重建，因此不进入主备份。如果后续需要
DeepH-E3 兼容层，再批量生成 `hamiltonians.h5`、`overlaps.h5` 和
`density_matrices.h5`。

## 为什么不保存全量 HamGNN graph cache

hn29 的 H 和 DM graph cache 各约 7.327 TB，总计 14.654 TB。两者重复保存
邻接关系、周期平移、overlap 和填充到 `40 x 40` 的 float32 block；并且
绑定当前 `NAO_MAX`、edge 定义、dtype 和 PyG 版本。这些属于可重建的
模型 cache，不适合作为未来多任务大模型的唯一底座。

已保存的 10 个 golden graph 样例和 preprocessing snapshot 足以做重建回归测试。
如果开发期确实需要立即跑现有 HamGNN baseline，可在计算节点上由
`operators_npz` 再生成短期 cache，不应升级为长期备份。

## 电荷数据的保存口径

- 全量 cube 不是历史 `chg.cube` 的低精度密度体，而是由 binary restart
  的 float64/complex128 `rho(G)` 重建。
- 保存 cube 是因为它是 Charge3Net 的直接训练接口，而且 43K 样本的
  FFT/文本转换开销不小。
- 不再保存同一密度的 ElectraFI CHGCAR 副本。hn26 restart-derived
  CHGCAR 约 858 GB，与 cube 是可转换的重复表示。
- 原有 102 个 ElectraFI 训练 blacklist ID 仅作为历史质量 mask 保存，
  不从全量多任务数据中删除。该 mask 针对 ElectraFI 训练异常，
  不等同于 restart-derived cube 无效。

## 目标目录契约

```text
processed/multitask_ready_v1/
├── operators_npz/
│   └── <material_id>/
│       ├── rh.npz
│       ├── rs.npz
│       ├── rdm.npz
│       ├── lat.dat / rlat.dat
│       ├── site_positions.dat / frac_positions.dat
│       ├── element.dat / orbital_types.dat
│       └── info.json
├── charge3net_cubes/
│   └── <material_id>.cube
├── source_metadata/
├── quality_masks/
├── split.json
├── manifest.csv
├── charge3net_all_cubes.txt
├── charge3net_split.json
└── summary.json
```

## 执行与验收

实际拷贝脚本已准备，默认有显式容量保护：

```bash
CONFIRM_FULL_READY=YES bash commands/backup_multitask_ready_full.sh all
```

拷贝完成后脚本会生成便携 manifest，并确认：

- 两层均为 43,851 个相同 ID；
- 每个算符样本都有 10 个必需文件；
- 目标树中无软链接、无 HDF5 重复文件；
- split 仍为 39,851 / 2,000 / 2,000；
- Charge3Net 列表使用备份后的绝对路径，不保留 hn26 `/ssd` 路径。

