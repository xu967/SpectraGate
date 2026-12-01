# SpectraGate 论文与代码映射

本文档将论文中的每个组件映射到具体代码位置，便于复现与二次开发。

## 对应关系总览

论文：SpectraGate: Learnable Band Decomposition and State-Regularized Fusion for Visible-Infrared Object Detection
核心配置：`spectragate/cfg/models/mm/11/spectragate-cascade.yaml`
融合模块：`spectragate/nn/modules/fusion/cascade.py`

| 论文组件 | 论文章节/公式 | 代码实现 | 代码位置 |
|---|---|---|---|
| 双分支骨干 RGB/IR | Stage 1，Eq. (1) | YAML backbone 双路（RGB 层 0-10，X 层 11-21），按 `'RGB'`/`'X'` 标签路由 | `spectragate-cascade.yaml`；`spectragate/nn/mm/router.py` |
| 可学习频带分解 | Section III-B，Eq. (2) | `MBSG` 内的 sigmoid 标量截止频率与频带掩码；parse_model 支持注入 `fixed_cutoff` | `cascade.py`；`spectragate/nn/tasks.py` |
| LMSG 模态内多频带谱门控 | Section III-C，Eq. (3)-(4) | `LMSG`，内含 `MBSG` 多频带谱门控 | `cascade.py` |
| CPSE 共轭交叉功率谱增强 | Section III-D，Eq. (5)-(7) | `CPSE`，跨谱共轭注意力与带符号门控 | `cascade.py` |
| CCSF 跨模态共轭谱融合 | Section III-E，Eq. (8)-(10) | `CCSF`，含 `CrossSpectrumAttention` 共轭跨谱注意力 + `FDFFN` + 拼接投影 | `cascade.py` |
| FSCL 状态约束损失 | Section III-F，Eq. (11)-(16) | 检测损失中累加 spectral / gate / cutoff 三项正则化 | `spectragate/utils/loss.py`；`cascade.py` |
| FPN + 多尺度检测头 | Stage 3 | YAML head 层 30-42，PAN 风格 + Detect 头 | `spectragate-cascade.yaml` head 段 |

## 层级部署映射

论文：P3/P4 用 LMSG → CPSE → CCSF 三级级联，P5 用 LMSG → CCSF 两级级联，省略 CPSE。

| 特征层级 | 论文部署 | YAML 层 | 代码级联 |
|---|---|---|---|
| P3 | LMSG → CPSE → CCSF | 22-24 | `LMSG` → `CPSE` → `CCSF` |
| P4 | LMSG → CPSE → CCSF | 25-27 | `LMSG` → `CPSE` → `CCSF` |
| P5 | LMSG → CCSF | 28-29 | `LMSG` → `CCSF` |

## 损失与训练超参

| 项目 | 论文 | 代码入口 |
|---|---|---|
| λ_s 谱平衡权重 | 0.03 | `train.py` 中 `fusion_spectral_weight`（默认 0.03） |
| λ_g 门控激活权重 | 0.005 | 默认 0.005 |
| λ_c 截止频率权重 | 0.001 | 默认 0.001 |
| 优化器 | SGD，lr=1e-2 | `--optimizer SGD` |
| 轮数 | 200 | `--epochs 200` |
| 输入尺寸 | 640×640 | `--imgsz 640` |
| 模型规模 | m（10.14M 参数） | `--scale m` |

FSCL 三项正则化与论文公式对应：spectral 对应 R_spec 与 R_out，gate 对应 R_gate，cutoff 对应 R_cut。训练时仅在训练损失中累加，推理无额外开销。

## 数据加载

- 多模态数据由 `YOLOMultiModalImageDataset` 加载（`spectragate/data/dataset.py`）
- 数据 YAML 用 `modality_used` 与 `modality` 字段配置 rgb/ir 双目录
- 推理时缺省模态自动零填充（`predict.py` 不传 `--ir` 时）
