# 迁移学习课程笔记 & DANN 无监督域自适应复现（PyTorch · MNIST → MNIST-M）

> 2026 秋季《迁移学习》课程仓库：课件笔记 + 期末大作业「DANN 无监督域自适应复现与消融」（MNIST → MNIST-M）。<br>
> English: Course materials & final project for *Transfer Learning* (Fall 2026) — reproducing **DANN** (Domain-Adversarial Neural Network) on MNIST → MNIST-M.

**汇报人 / Author**：黄浩博　**汇报日期**：2026-12-09

<br>

## 先去哪：按需求直达

**结果速览**：source-only 35.46% → CORAL 53.00% → DANN 92.95%（5 seed 均值 93.85% ± 1.61%）。目标域零标注，+57.5 个百分点。

- **复习/速通课程** → [迁移学习笔记.md](课件/迁移学习笔记.md)：覆盖迁移学习概论、CS330 多任务/域自适应/域泛化/元学习/终身学习、Long 理论、后训练与 PEFT、世界模型，含课件勘误与自测题。
- **参考期末汇报** → [DANN域自适应汇报.pptx](个人展示/DANN域自适应汇报.pptx) · [PPT 的 PDF 预览](个人展示/DANN域自适应汇报.pdf) · [逐字稿.md](个人展示/逐字稿.md) · [逐字稿.pdf](个人展示/逐字稿.pdf)。12 页，含 t-SNE 演化、消融与局限。
- **先确认环境能跑** → 见下方复现区的 `--smoke`（约 1 分钟）。

<details>
<summary>9 分钟汇报结构与设计思路（点击展开）</summary>

**汇报怎么讲**：12 页按 9 分钟设计。开头先讲清「为什么是迁移学习」——源域有标签、目标域无标注且分布不同，不迁移的基线直接失败；随后讲清「如何迁移」——用梯度反转层做特征层对抗对齐，再用消融说明 λ 调度为什么不能省。时间分配：第 1–9 页约 6 分钟，第 10 页消融 2 分钟，第 11 页收尾 1 分钟；Q&A 翻逐字稿文末。

这套汇报不是论文复读：目标域背景由程序化纹理自建而非照搬 BSDS500，方法谱系里补了 CORAL 同骨干对照，对 λ 调度做了多 seed 消融，并从固定 λ 的重复崩溃里给出终态权重诊断——结论来自这里跑出来的数据，论文只提供起点。

</details>

<details>
<summary>迁移学习笔记 17 章目录（点击展开）</summary>

- **0.** 速览：一张知识地图
- **1.** 迁移学习概论（课件 60 页）
- **2.** 多任务学习（Stanford CS330）
- **3.** 领域自适应（CS330）
- **4.** DANN 原始论文
- **5.** 领域泛化（CS330）
- **6.** 迁移学习理论（Long，IJCAI 2021）
- **7.** 大模型时代的迁移：后训练与参数高效微调（PEFT）
- **8.** 世界模型（卢志武）
- **9.** 元学习与少样本学习（卢志武）
- **9A.** 无监督预训练与少样本学习（CS330 Lec 8–9）
- **9B.** 元学习中的任务构造与记忆化（CS330 Lec 10）
- **9C.** 终身学习（CS330 Lec 11）
- **10.** 勘误与疑点汇总
- **11.** 大作业与研讨课要求
- **12.** 自测清单
- **附**：文件—章节对照表

</details>

<br>

## 主结果：特征对齐与准确率跃升

<table>
<tr>
<td width="50%" valign="top"><b>特征演化：25 帧 / 50 epoch</b><br><img src="个人展示/outputs/dann_tsne_evolution.gif" alt="DANN 训练中源域与目标域特征的 t-SNE 演化"></td>
<td width="50%" valign="top"><b>目标域准确率：35.46% → 92.95%</b><br><img src="个人展示/outputs/compare.png" alt="source-only 与 DANN 目标域准确率柱状图"></td>
</tr>
</table>

蓝点是源域 MNIST，红点是目标域 MNIST-M。两团从分离走向混合，对应目标域准确率上升。帧间坐标系一致：先把 25 帧的特征拼在一起做一次降维，再按帧切分，不是逐帧独立降维。

<br>

## 用的什么模型：DANN（Domain-Adversarial Neural Network）

复现 Ganin & Lempitsky（ICML 2015）的 DANN，在 MNIST → MNIST-M 上做**无监督域自适应**（目标域零标注）。

### 架构（三组件 + 一个特殊层）

| 组件 | 结构 | 作用 |
|---|---|---|
| 特征提取器 $G_f$ | Conv5×5(32) → Conv5×5(48) → FC 768 | 提取域不变特征 |
| 标签预测器 $G_y$ | FC 100 → 100 → 10 | 源域标签分类 |
| 域判别器 $G_d$ | FC 100 → 2 | 判别样本来自源域/目标域 |
| **梯度反转层 GRL** | 前向恒等，反向梯度 × (−λ) | 把域判别损失变成特征对齐的推力 |

### 训练设定（全部可在 `src/dann_mnistm.py` 参数里改）

- 优化器：SGD（momentum=0.9），lr=0.01，batch=128（源/目标各 64），50 epoch，seed=42，Intel Arc XPU
- λ 调度：$\lambda_p = \frac{2}{1 + e^{-10p}} - 1$（$p$ 为训练进度）；学习率 $\mu_p = \frac{\mu_0}{(1 + 10p)^{0.75}}$
- 数据：源域 MNIST（黑底白字）→ 目标域 MNIST-M（**本实验自建版本：程序化纹理背景**，非论文的 BSDS500 版）

<br>

## 核心结果

| 设定 | 目标域准确率 |
|---|---|
| source-only（不迁移） | 35.46% |
| CORAL（二阶对齐基线） | 53.00% |
| DANN，γ=2（调度过慢） | 83.30% |
| DANN，γ=10（论文调度） | **93.85% ± 1.61%**（5 seed：92.95 / 95.98 / 91.85 / 94.84 / 93.65） |
| DANN，λ 固定为 1 | 同 seed 多次运行不可复现：75–95% 收敛与约 11% 塌缩间跳变 |

迁移增益 **+57.5 个百分点**（seed42：35.46% → 92.95%）。γ=10 五个种子全部收敛，区间 91.85–95.98%。

固定 λ=1 不能只用单次结果对比：同一 seed 多次运行会在收敛与塌缩之间跳变。seed43 五次为 93.49 / 11.35 / 93.54 / 95.31 / 91.44%，seed46 五次为 11.33 / 90.77 / 84.57 / 11.35 / 75.93%；15 次首次运行中 11 次塌缩。终态权重诊断显示，13 例非 NaN 塌缩的判别器输出 bias 标准差均为 0，极端个例 seed44 输出层权重 L2 达 32855。这是第 50 轮快照，因果顺序属于推断。结论限定本 10 分类、本实现设定，详见笔记第 10 章。

<br>

## 关键图

**任务输入：黑白手写数字 → 彩色纹理背景**

![源域 MNIST 与目标域 MNIST-M 样本对比](个人展示/outputs/sample_grid.png)

<table>
<tr>
<td width="50%" valign="top"><b>四种设定的消融曲线</b><br><img src="个人展示/outputs/ablation_curves.png" alt="source-only / γ=2 / γ=10 / λ 固定 1 四条曲线"></td>
<td width="50%" valign="top"><b>DANN 训练曲线</b><br><img src="个人展示/outputs/dann_curves.png" alt="目标域准确率与域判别器曲线"></td>
</tr>
</table>

<br>

## 局限

- **背景不同**：目标域用程序化纹理而非论文的 BSDS500 真实照片。基线 35.46% 对论文 57.49%，seed42 的 92.95% 对论文 81.49%，提升 +57.5 点对 +24.0 点。方向与机制一致，绝对数字不能横向比较。
- **样本与模型覆盖有限**：只用一个骨干网络；γ=10 跑了 5 个种子，CORAL 只有单个未调参对照（53.00%）。没有跨架构验证，也没做统计显著性检验。
- **任务较简单**：10 分类手写数字。课件里“迁移强度失控导致负迁移”的现象，在本设定下表现为固定 λ 时的优化塌缩（输出锁死在多数类 11.35%）。机理能否推广到复杂任务，本实验没有验证。
- **诊断证据的边界**：权重诊断是第 50 轮的终态快照，因果顺序属于推断；proxy A-distance 用对抗判别器 G_d 的在线错误率估算，不是标准协议里冻结特征后另训线性 SVM 的结果；固定 λ 的 15 次首跑中有 1 次 ep1 即 NaN 发散，这类数值失稳没有单独展开。

<br>

## 参考论文

1. Ganin & Lempitsky. *Unsupervised Domain Adaptation by Backpropagation*. ICML 2015. [arXiv:1409.7495](https://arxiv.org/abs/1409.7495) — DANN 与梯度反转层，λ 渐进调度。
2. Sun, Feng & Saenko. *Return of Frustratingly Easy Domain Adaptation*. AAAI 2016 — CORAL，对齐特征的均值与协方差。
3. Ben-David et al. *Analysis of Representations for Domain Adaptation*. NIPS 2006 — H∆H 散度与 proxy A-distance。
4. Pan & Yang. *A Survey on Transfer Learning*. IEEE TKDE 22(10), 2010 — 迁移学习设定与术语。
5. Long. *Transfer Learning: Theories, Algorithms, and Open Library*. FTL-IJCAI 2021 Tutorial — 方法谱系。

<br>

## 目录结构

```
├── 课件/                  # 全部课程材料：课件 PDF/PPTX（不入库）+ 迁移学习笔记.md（入库）
├── 个人展示/              # 期末大作业
│   ├── src/               # 训练/CORAL/绘图/诊断/环境自检脚本
│   ├── outputs*/          # 精选图表入库；feat/ 与 ckpt 忽略
│   ├── DANN域自适应汇报.pptx · .pdf · 逐字稿.md · .pdf   # 上场材料（12 页）
│   └── README.md          # 项目说明与复现命令
```

<br>

## 复现

PyTorch 与 torchvision 按设备选一条（代码自动选择 xpu → cuda → cpu）：

```bash
# Intel Arc XPU（本机环境，torch 2.9.0+xpu / torchvision 0.24.0+xpu）
pip install torch==2.9.0+xpu torchvision==0.24.0+xpu --index-url https://download.pytorch.org/whl/xpu
# NVIDIA CUDA / 纯 CPU / Mac：去 pytorch.org 按平台选对应命令安装 torch + torchvision
```

然后装其余依赖（numpy / matplotlib / scikit-learn / pillow）：

```bash
pip install -r 个人展示/requirements.txt
# 1 分钟冒烟测试：先确认环境与数据管线通不通
python 个人展示/src/dann_mnistm.py --smoke
# 主结果（γ=10，约 15 分钟/50 epoch，Intel Arc 核显；CUDA 快于 CPU）
python 个人展示/src/dann_mnistm.py --mode dann --epochs 50
# CORAL 基线
python 个人展示/src/coral_baseline.py --epochs 50
# 固定 λ 消融
python 个人展示/src/dann_mnistm.py --mode dann --epochs 50 --fixed-lambda
```

`constraints.txt` 只作本机环境版本记录，安装命令不强制使用；本机用的 `+xpu` 轮子不在 PyPI 默认源，CUDA/CPU 用户不要套用。

<br>

## 关于课件

`课件/` 下的 PDF/PPTX 为任课教师材料，受版权与体积（单个最大 152MB）限制**不入库**。自撰的《迁移学习笔记.md》已入库，覆盖全部课件，含勘误与自测题。

DANN 原论文（Ganin & Lempitsky, ICML 2015）公开电子版见上方参考论文列表第 1 条（arXiv:1409.7495）。

<br>

## 授权

代码（`个人展示/src/`）采用 MIT，见 [LICENSE](LICENSE)。
自撰笔记、PPT、逐字稿等非代码材料采用 CC BY-NC-SA 4.0，见 [LICENSE-ASSETS.md](LICENSE-ASSETS.md)。
课件原件版权归任课教师，未入库。
