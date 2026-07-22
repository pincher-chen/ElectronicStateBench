# HamGNN2 训练指南 / Training Guide

## 数据准备 / Data Preparation

✅ **已完成 / Completed:**

- 训练数据集: `dataset/train.txt` (28,177 samples)
- 验证数据集: `dataset/val.txt` (2,000 samples)
- 测试数据集: `dataset/test.txt` (2,000 samples)
- 数据文件: `dataset/*.pt` (32,177 .pt files)

## 配置文件 / Configuration

配置文件位于: `config/config.yaml`

关键配置 / Key configurations:
- `graph_data_path: ./dataset` - 数据目录 (包含 .pt 文件和 split 文件)
- `data_format: pt` - 使用 PyTorch .pt 文件格式
- `batch_size: 1` - 批次大小
- `max_epochs: 3000` - 最大训练轮数
- `lr: 0.01` - 初始学习率
- `num_gpus: 1` - 使用的 GPU 数量

## 代码修改 / Code Modifications

已对 `data/graph_data.py` 进行扩展以支持 .pt 文件格式:

1. **新增 `PTGraphDataset` 类** - 支持从 .pt 文件列表加载数据
2. **修改 `graph_data_module.setup()`** - 自动检测 train.txt/val.txt/test.txt 并使用 .pt 格式
3. **修改 `graph_data_module.prepare_data()`** - 支持目录格式的数据路径

## 训练方法 / Training Methods

### 方法 1: 交互式训练 / Interactive Training

```bash
# 激活环境 / Activate environment
conda activate hamnew

# 检查配置 / Check setup
python check_setup.py

# 开始训练 / Start training
bash train.sh

# 或使用自定义配置文件 / Or use custom config
bash train.sh path/to/config.yaml
```

### 方法 2: SLURM 批处理作业 / SLURM Batch Job

```bash
# 提交训练任务 / Submit training job
sbatch submit_train.sh

# 查看任务状态 / Check job status
squeue -u $USER

# 查看日志 / View logs
tail -f logs/train_<job_id>.log
tail -f logs/train_<job_id>.err
```

### 方法 3: 直接使用 Python / Direct Python

```bash
conda activate hamnew
python main.py --config config/config.yaml
```

## 监控训练 / Monitor Training

### TensorBoard

```bash
# 启动 TensorBoard / Start TensorBoard
tensorboard --logdir=./

# 在浏览器中打开 / Open in browser
# http://localhost:6006
```

### 查看日志 / View Logs

- SLURM 作业日志: `logs/train_<job_id>.log`
- TensorBoard 日志: `lightning_logs/`
- 模型检查点: `checkpoints/` (自动保存)

## 目录结构 / Directory Structure

```
HamGNN2/
├── config/
│   └── config.yaml          # 训练配置 / Training configuration
├── dataset/
│   ├── train.txt            # 训练集文件列表 / Training file list
│   ├── val.txt              # 验证集文件列表 / Validation file list
│   ├── test.txt             # 测试集文件列表 / Test file list
│   └── *.pt                 # 数据文件 / Data files
├── data/
│   └── graph_data.py        # 数据加载模块 / Data loading module
├── logs/                    # SLURM 日志 / SLURM logs
├── main.py                  # 主训练脚本 / Main training script
├── train.sh                 # 训练脚本 / Training script
├── submit_train.sh          # SLURM 提交脚本 / SLURM submission script
└── check_setup.py           # 配置检查脚本 / Setup checker
```

## 故障排查 / Troubleshooting

### 1. 找不到模块 / Module not found

```bash
# 确保激活了正确的环境 / Ensure correct environment is activated
conda activate hamnew
```

### 2. GPU 不可用 / GPU not available

检查配置文件中的 `num_gpus` 设置，或查看 SLURM 脚本中的 `#SBATCH --gres=gpu:1`

### 3. 数据加载错误 / Data loading error

```bash
# 运行检查脚本 / Run check script
python check_setup.py

# 验证数据文件存在 / Verify data files exist
ls dataset/*.pt | head -10
```

### 4. 内存不足 / Out of memory

- 减小 `batch_size`
- 减小 `num_workers`
- 设置 `preload: 0` (在 config.yaml 的 dataset_params 中)

## 训练参数调整 / Training Parameter Tuning

在 `config/config.yaml` 中可以调整:

- `batch_size`: 批次大小 (当前: 1)
- `lr`: 学习率 (当前: 0.01)
- `lr_decay`: 学习率衰减 (当前: 0.5)
- `lr_patience`: 学习率调整等待轮数 (当前: 5)
- `max_epochs`: 最大训练轮数 (当前: 3000)
- `stop_patience`: 早停等待轮数 (当前: 30)
- `num_workers`: 数据加载进程数 (建议: 4-8)
- `preload`: 预加载样本数 (0=不预加载, >0=预加载前N个样本)

## 注意事项 / Notes

1. 首次运行会自动加载数据集，可能需要一些时间
2. 模型检查点会自动保存在当前目录
3. 使用 Ctrl+C 可以安全停止训练（会保存检查点）
4. 建议在训练前备份重要配置文件

## 下一步 / Next Steps

训练完成后:

1. 查看 TensorBoard 了解训练过程
2. 在测试集上评估模型
3. 根据结果调整超参数
4. 使用训练好的模型进行预测

---

如有问题，请检查:
- 日志文件: `logs/train_*.log`
- TensorBoard: `tensorboard --logdir=./`
