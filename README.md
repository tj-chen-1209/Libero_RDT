# Chensiqi 工作目录

本目录包含机器人学习相关项目，主要基于 **RDT (Robot Diffusion Transformer)** 在 **LIBERO** 数据集上的微调工作。

## 📁 项目结构

```
chensiqi/
├── LIBERO/                    # LIBERO 基准测试框架
└── RDT_libero_finetune/       # RDT 模型在 LIBERO 上的微调项目（主要工作目录）
```

---

## 🚀 RDT LIBERO 微调项目

### 项目简介

RDT (Robot Diffusion Transformer) 是一个用于机器人操作的多模态 Transformer 模型，结合了扩散模型和 Transformer 架构。本项目在 LIBERO 机器人操作基准数据集上进行全参数微调。

**当前配置：**
- ✅ 使用 **全参数微调（Full Fine-tuning）** - 获得最佳性能
- ✅ 基于 **LIBERO** 数据集（支持 libero_10, libero_90, libero_spatial, libero_object, libero_goal）
- ✅ DeepSpeed 分布式训练加速
- ✅ WandB 实验跟踪和可视化
- ✅ 支持从 checkpoint 恢复训练

### 快速开始

#### 1. 进入项目目录

```bash
cd /home/chensiqi/chensiqi/RDT_libero_finetune
```

#### 2. 激活 Conda 环境

```bash
# 使用项目配置的 conda 环境
source /share_data/zhukefei/miniconda3/etc/profile.d/conda.sh
conda activate rdt
```

#### 3. 全参数微调训练（主要使用）

```bash
bash finetune_sft.sh
```

**脚本会自动进行以下操作：**
1. 显示详细的训练配置（数据集、模型、超参数等）
2. 请求确认（输入 `yes` 继续）
3. 创建输出目录和日志
4. 激活 conda 环境
5. 清理 Python 缓存
6. 启动 DeepSpeed 分布式训练

#### 4. 训练配置说明

编辑 `finetune_sft.sh` 中的关键参数：

```bash
# ============ 核心配置 ============
dataset_name="libero_10"              # 数据集选择
                                      # 可选: libero_10, libero_90, 
                                      #       libero_spatial, libero_object, libero_goal

finetune_method="Full"                # 全参数微调（推荐）
model_size="1B"                       # 模型大小
seed=42                               # 随机种子

# 基础模型路径
base_model_name="libero90-ckpt65k"
BASE_MODEL_PATH="./checkpoints/rdt-finetune-1b-20251119_122234/checkpoint-65000"

# ============ 训练超参数 ============
TRAIN_BATCH_SIZE=48                   # 训练批次大小（根据显存调整）
SAMPLE_BATCH_SIZE=32                  # 采样批次大小
NUM_SAMPLE_BATCHES=4                  # 采样批次数量
LEARNING_RATE=1e-4                    # 学习率
LR_SCHEDULER="constant"               # 学习率调度器
MAX_TRAIN_STEPS=200000                # 最大训练步数
CHECKPOINTING_PERIOD=1000             # checkpoint 保存间隔
SAMPLE_PERIOD=500                     # 采样评估间隔
CHECKPOINTS_TOTAL_LIMIT=40            # 保留的 checkpoint 数量
DATALOADER_NUM_WORKERS=8              # 数据加载线程数
STATE_NOISE_SNR=40                    # 状态噪声信噪比

# ============ 恢复训练（可选）============
# 取消注释以从之前的 checkpoint 继续训练
# RESUME_CHECKPOINT="./checkpoints/RDT-1B-Full-libero_spatial-from_libero90-ckpt65k-20251205_120229/checkpoint-27000"
```

#### 5. 监控训练

**查看实时日志：**
```bash
# 方式1：如果使用 nohup 后台运行
tail -f nohup.out

# 方式2：查看 WandB 面板
# 访问 https://wandb.ai/ 查看实验曲线
```

**检查输出目录：**
```bash
# 输出目录格式：./checkpoints/RDT-{model_size}-{method}-{dataset}-from_{base_model}-{timestamp}
ls -lh ./checkpoints/

# 查看训练配置
cat ./checkpoints/RDT-1B-Full-libero_10-from_libero90-ckpt65k-*/training_config.txt
```

#### 6. 从 Checkpoint 恢复训练

如果训练中断，可以从最新的 checkpoint 恢复：

```bash
# 编辑 finetune_sft.sh，取消注释并设置 RESUME_CHECKPOINT：
RESUME_CHECKPOINT="./checkpoints/RDT-1B-Full-libero_10-from_libero90-ckpt65k-20251208_143022/checkpoint-5000"

# 然后重新运行
bash finetune_sft.sh
```

### 📊 实验结果总结

以下是在不同 LIBERO 数据集上的评估成功率（每个任务 5 条轨迹）：

#### LIBERO-10（全参数微调）
- **Checkpoint**: 38,000 步
- **整体成功率**: 28.00% (14/50)
- **评估时间**: 2026-01-02
- **微调方法**: Full Fine-tuning
- **逐任务成功率**:
  - Task 0: 60% (3/5) | Task 1: 20% (1/5) | Task 2: 40% (2/5)
  - Task 3: 0% (0/5)  | Task 4: 0% (0/5)  | Task 5: 100% (5/5) ⭐
  - Task 6: 20% (1/5) | Task 7: 20% (1/5) | Task 8: 0% (0/5)
  - Task 9: 20% (1/5)

#### LIBERO-Spatial（全参数微调）
- **Checkpoint**: 41,000 步
- **整体成功率**: 34.00% (17/50)
- **评估时间**: 2025-12-29
- **微调方法**: Full Fine-tuning  
- **逐任务成功率**:
  - Task 0: 60% (3/5) | Task 1: 0% (0/5)   | Task 2: 40% (2/5)
  - Task 3: 40% (2/5) | Task 4: 0% (0/5)   | Task 5: 0% (0/5)
  - Task 6: 100% (5/5) ⭐ | Task 7: 60% (3/5) | Task 8: 20% (1/5)
  - Task 9: 20% (1/5)

#### LIBERO-Object（LoRA 微调）
- **Checkpoint**: 25,000 步（LoRA）
- **Base Model**: checkpoint-40,000
- **整体成功率**: 92.00% (46/50) 🔥
- **评估时间**: 2026-01-03
- **微调方法**: LoRA 微调
- **逐任务成功率**:
  - Task 0: 100% (5/5) ⭐ | Task 1: 80% (4/5) | Task 2: 100% (5/5) ⭐
  - Task 3: 80% (4/5)  | Task 4: 80% (4/5)  | Task 5: 100% (5/5) ⭐
  - Task 6: 100% (5/5) ⭐ | Task 7: 100% (5/5) ⭐ | Task 8: 100% (5/5) ⭐
  - Task 9: 80% (4/5)

#### LIBERO-Goal（LoRA 微调）
- **Checkpoint**: 14,000 步（LoRA）
- **Base Model**: checkpoint-30,000
- **整体成功率**: 82.00% (41/50) 🔥
- **评估时间**: 2026-01-04
- **微调方法**: LoRA 微调
- **逐任务成功率**:
  - Task 0: 100% (5/5) ⭐ | Task 1: 100% (5/5) ⭐ | Task 2: 80% (4/5)
  - Task 3: 40% (2/5)  | Task 4: 100% (5/5) ⭐ | Task 5: 100% (5/5) ⭐
  - Task 6: 80% (4/5)  | Task 7: 100% (5/5) ⭐ | Task 8: 60% (3/5)
  - Task 9: 60% (3/5)

**主要发现：**
- ✅ **LIBERO-Object** 和 **LIBERO-Goal** 取得了优异的成功率（82%-92%）
- ✅ LoRA 微调在 Object 和 Goal 任务上表现出色
- 🔄 LIBERO-10 和 LIBERO-Spatial 还有改进空间，可以尝试：
  - 增加训练步数
  - 调整学习率
  - 尝试不同的 checkpoint
  - 增加数据增强

**评估结果位置**: `/home/chensiqi/chensiqi/RDT_libero_finetune/outs/eef_trajectories/`

---

### 项目文件说明

```
RDT_libero_finetune/
├── finetune_sft.sh              # 全参数微调脚本（主要使用）⭐
├── finetune_lora_sft.sh         # LoRA 微调脚本（轻量级）
├── main_sft.py                  # 训练主程序
├── configs/                     # 配置文件
│   └── zero2.json              # DeepSpeed ZeRO-2 配置
├── train/                       # 训练相关代码
│   ├── dataset_sft.py          # 数据集加载
│   └── train_sft.py            # 训练逻辑
├── models/                      # 模型定义
├── checkpoints/                 # checkpoint 保存目录
├── data/                        # 数据目录
├── logs/                        # 日志目录
├── wandb/                       # WandB 本地缓存
├── outs/                        # 评估输出（已忽略）
├── environment.yml              # Conda 环境配置
└── requirements.txt             # Python 依赖
```

### 训练输出说明

每次训练会生成：
```
./checkpoints/RDT-1B-Full-{dataset}-from_{base}-{timestamp}/
├── checkpoint-1000/             # 每个 checkpoint 目录
│   ├── pytorch_model.bin
│   ├── config.json
│   └── ...
├── checkpoint-2000/
├── ...
├── training_config.txt          # 训练配置记录
└── logs/
    └── training_config_*.log    # 详细日志
```

### 常见问题

**Q: 显存不足怎么办？**
```bash
# 减小 TRAIN_BATCH_SIZE 或使用 LoRA 微调
TRAIN_BATCH_SIZE=24  # 从 48 减到 24
```

**Q: 如何更换数据集？**
```bash
# 编辑 finetune_sft.sh
dataset_name="libero_spatial"  # 或 libero_object, libero_goal 等
```

**Q: 训练需要多久？**
```
全参数微调（200k steps）：
- 8xA100 GPU: 约 24-48 小时
- 实际时间取决于硬件配置和数据集大小
```

---

## 📤 Git 推送指南

### 基本推送流程

```bash
# 1. 进入仓库目录
cd /home/chensiqi/chensiqi

# 2. 查看状态
git status

# 3. 添加文件
git add .

# 4. 提交更改
git commit -m "描述你的更改内容"

# 5. 推送到 GitHub
git push origin main
```

### 快速推送（一行命令）

```bash
cd /home/chensiqi/chensiqi && git add . && git commit -m "更新训练代码" && git push origin main
```

### 常用 Git 命令

```bash
# 查看提交历史
git log --oneline -10

# 查看远程仓库
git remote -v

# 拉取最新代码
git pull origin main

# 查看文件差异
git diff

# 撤销未提交的更改
git checkout -- <文件名>

# 创建新分支
git checkout -b feature/new-experiment

# 切换分支
git checkout main
```

### GitHub 仓库信息

- **SSH URL**: `git@github.com:tj-chen-1209/Libero_RDT.git`
- **HTTPS URL**: `https://github.com/tj-chen-1209/Libero_RDT`
- **主分支**: `main`
- **认证方式**: SSH 密钥（已配置）

### 推送注意事项

⚠️ **推送前检查清单：**
```bash
# 1. 确认不推送大文件（checkpoint、数据集等）
git status | grep -E "checkpoint|data/datasets|wandb/|\.bin$|\.pth$"

# 2. 检查 .gitignore 是否正确配置
cat .gitignore

# 3. 避免推送敏感信息（API keys、密码等）
```

💡 **建议的 .gitignore 内容：**
```
# 大文件和训练产物
checkpoints/
wandb/
data/datasets/
*.bin
*.pth
*.safetensors

# 日志和缓存
logs/
*.log
__pycache__/
*.pyc

# 环境配置
.env
*.swp
```

---

## 🔧 系统信息

- **主机**: jump-server
- **用户**: chensiqi
- **工作目录**: /home/chensiqi/chensiqi
- **SSH 密钥**: 已配置 (~/.ssh/id_rsa.pub)

---

## 📚 参考资源

- **RDT 论文**: [Robot Diffusion Transformer](https://arxiv.org)
- **LIBERO 基准**: [LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://libero-project.github.io/)
- **DeepSpeed**: [https://www.deepspeed.ai/](https://www.deepspeed.ai/)
- **WandB**: [https://wandb.ai/](https://wandb.ai/)

---

## 📝 更新日志

- **2026-01-08**: 初始化 Git 仓库，配置全参数微调训练流程
- 使用 finetune_sft.sh 进行 LIBERO 数据集的全参数微调
- 配置 SSH 密钥，推送代码到 GitHub

---

**最后更新**: 2026-01-08
**维护者**: tj-chen-1209
