# 快速开始 / Quick Start

## ✅ 环境状态 / Environment Status

```
✓ 数据已准备完成 (32,177 个样本)
✓ 配置文件已更新
✓ 代码已支持 .pt 格式
✓ 训练脚本已创建
```

## 🚀 立即开始训练 / Start Training Now

### 在计算节点上交互式训练 / Interactive on Compute Node

```bash
conda activate hamnew
bash train.sh
```

### 提交到 SLURM 队列 / Submit to SLURM Queue

```bash
sbatch submit_train.sh
```

## 📊 监控训练 / Monitor Training

```bash
# 查看 SLURM 作业 / View SLURM job
squeue -u $USER

# 实时查看日志 / Watch log in real-time
tail -f logs/train_*.log

# 启动 TensorBoard / Start TensorBoard
tensorboard --logdir=./
```

## 📁 重要文件 / Important Files

| 文件 | 说明 |
|------|------|
| `config/config.yaml` | 训练配置（已配置好） |
| `dataset/train.txt` | 训练集列表 (28,177 samples) |
| `dataset/val.txt` | 验证集列表 (2,000 samples) |
| `dataset/test.txt` | 测试集列表 (2,000 samples) |
| `train.sh` | 交互式训练脚本 |
| `submit_train.sh` | SLURM 提交脚本 |
| `check_setup.py` | 环境检查脚本 |

## 🔧 代码修改总结 / Code Changes Summary

### 1. 扩展了 `data/graph_data.py`
- 新增 `PTGraphDataset` 类支持 .pt 文件
- 修改 `setup()` 自动检测并加载 train.txt/val.txt/test.txt
- 修改 `prepare_data()` 支持目录格式数据路径

### 2. 更新了 `config/config.yaml`
```yaml
dataset_params:
  graph_data_path: ./dataset  # 指向包含 .pt 文件的目录
  data_format: pt              # 使用 .pt 格式
```

### 3. 创建了训练脚本
- `train.sh` - 交互式训练
- `submit_train.sh` - SLURM 批处理
- `check_setup.py` - 环境检查

## ⚙️ 关键配置参数 / Key Configuration

```yaml
batch_size: 1           # 批次大小
max_epochs: 3000        # 最大训练轮数
lr: 0.01                # 初始学习率
lr_patience: 5          # 学习率调整等待轮数
stop_patience: 30       # 早停等待轮数
num_gpus: 1             # GPU 数量
```

## 📝 下一步建议 / Next Steps

1. **检查环境** (可选):
   ```bash
   conda activate hamnew
   python check_setup.py
   ```

2. **开始训练**:
   ```bash
   sbatch submit_train.sh
   ```

3. **监控进度**:
   ```bash
   # 查看日志
   tail -f logs/train_*.log
   
   # 或使用 TensorBoard
   tensorboard --logdir=./
   ```

## 🐛 常见问题 / FAQ

**Q: 如何修改批次大小？**
A: 编辑 `config/config.yaml`，修改 `batch_size` 参数

**Q: 训练多久会保存模型？**
A: 自动保存验证损失最低的模型到 checkpoints/

**Q: 如何继续训练？**
A: 在 config.yaml 中设置：
```yaml
setup:
  resume: True
  checkpoint_path: path/to/checkpoint.ckpt
```

**Q: 如何只在测试集上评估？**
A: 修改 config.yaml:
```yaml
setup:
  stage: test  # 从 fit 改为 test
  checkpoint_path: path/to/checkpoint.ckpt
```

---

**准备就绪！现在可以开始训练了。** 🎉

详细文档请参考: `TRAINING_GUIDE.md`
