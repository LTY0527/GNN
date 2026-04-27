# 经典图神经网络节点分类对比实验

本项目用于完成《研究方法与前沿》课程期末课题：**经典图神经网络模型对比——节点分类任务**。  
实验围绕两个经典引文网络数据集 `Cora` 和 `CiteSeer` 展开，比较以下模型在节点分类任务上的表现：

- `MLP`
- `GCN`
- `GAT`
- `GraphSAGE`

在基础对比实验之外，项目还补充了一个更有研究意味的**拓扑消融实验**：

- `GCN (Real Graph)`
- `GCN (Degree-Preserving Shuffled Graph)`

这个消融实验通过**保持节点特征、标签和度分布不变，只随机重连边结构**，验证 GCN 的性能提升是否真正来自图拓扑，而不是仅仅来自模型形式本身。

---

## 1. 项目在做什么

在引文网络中：

- 每个节点表示一篇论文
- 每条边表示论文之间的引用关系
- 每个节点标签表示论文所属类别

本项目的目标是：

1. 读取 `Cora` 和 `CiteSeer` 图数据集
2. 训练多种经典模型进行节点分类
3. 对比不同模型的分类性能与训练效率
4. 使用消融实验验证图拓扑信息的重要性
5. 自动保存表格、日志与图像，支撑课程报告撰写

项目核心想回答三个问题：

1. **图拓扑是否重要**  
   为什么不使用边信息的 `MLP` 明显弱于 `GCN/GAT/GraphSAGE`？

2. **注意力机制是否值得**  
   `GAT` 是否带来了稳定收益？收益是否值得更高的训练开销？

3. **真实拓扑是否关键**  
   当保持度分布不变、但打乱真实边连接后，GCN 是否仍然有效？

---

## 2. 当前已实现内容

项目目前已经实现了以下功能：

- 统一的实验入口 `run.py`
- 命令行参数与实验配置管理
- `Planetoid` 数据集加载与特征归一化
- `MLP / GCN / GAT / GraphSAGE` 四类模型
- 基于验证集的最优 checkpoint 选取
- 多次重复实验统计 `mean ± std`
- `Accuracy / Macro-F1 / Loss / Runtime` 等指标记录
- `t-SNE` 节点嵌入可视化
- 混淆矩阵保存
- 跨模型、跨数据集结果汇总
- **degree-preserving edge shuffle 消融实验**

---

## 3. 项目目录结构

```text
.
|-- data/                         # 数据缓存目录
|-- docs/                         # 课程文档、说明材料
|-- outputs/
|   |-- checkpoints/             # 最优模型权重
|   |-- figures/                 # 原始 loss / t-SNE / confusion 图
|   |-- logs/                    # 每次 run 的详细 JSON 日志
|   |-- paper_figures/           # 论文插图整理目录
|   |   `-- matrix_grid_panels/  # 2×2 矩阵排版的单张插图面板
|   |-- predictions/             # 节点预测结果
|   |-- selected_logs/           # 适合上传 GitHub 的精选日志
|   `-- tables/                  # 汇总 CSV 表格
|-- results/                     # 单实验 summary 结果
|-- scripts/
|   |-- aggregate_results.py     # 汇总日志生成对比表
|   |-- run_cora_all.bat         # 跑 Cora 上四模型
|   |-- run_citeseer_all.bat     # 跑 CiteSeer 上四模型
|   |-- run_repeat_experiments.bat
|   |                              # 一次性跑完整主实验
|   `-- run_edge_shuffle_ablation.bat
|                                  # 跑 GCN 真实图 vs degree-shuffle 消融实验
|-- src/
|   |-- models/
|   |   |-- mlp.py
|   |   |-- gcn.py
|   |   |-- gat.py
|   |   |-- graphsage.py
|   |   `-- __init__.py
|   |-- config.py
|   |-- data.py
|   |-- engine.py
|   |-- utils.py
|   `-- __init__.py
|-- .gitignore
|-- README.md
|-- requirements.txt
`-- run.py
```

---

## 4. 各模块作用与调用关系

### 4.1 `run.py`

项目主入口。职责非常简单：

1. 调用 `src/config.py` 中的 `parse_args()`
2. 获得一个 `ExperimentConfig`
3. 调用 `src/engine.py` 中的 `run_experiment(config)`

也就是说，`run.py` 负责“启动”，真正的实验逻辑在 `src/` 内部。

---

### 4.2 `src/config.py`

负责管理实验配置，主要包括：

- 模型名称：`mlp / gcn / gat / graphsage`
- 数据集：`Cora / CiteSeer / PubMed`
- 训练超参数：`epochs / lr / hidden_dim / dropout / weight_decay`
- 设备：`cpu / cuda / auto`
- 图像保存开关
- **拓扑扰动设置**
  - `--edge-perturbation none`
  - `--edge-perturbation degree-shuffle`
  - `--edge-swap-ratio`

加入 `edge_perturbation` 之后，同一套训练框架既可以运行正常 GCN，也可以运行 degree-shuffle 消融版本。

---

### 4.3 `src/data.py`

负责：

- 使用 `Planetoid` 加载 `Cora / CiteSeer`
- 对节点特征执行 `NormalizeFeatures()`
- 兼容 `1D / 2D mask`
- 实现 **degree-preserving edge shuffle**

这里新增的核心函数是：

- `degree_preserving_edge_shuffle(data, seed, swap_ratio)`

这个函数通过 `double-edge swap` 的方式随机重连边：

- 保持节点数不变
- 保持边数不变
- 保持每个节点的度分布不变
- 尽量避免重复边与自环

因此它比“完全随机重连”更严谨，更适合写进课程报告作为消融实验。

---

### 4.4 `src/models/`

这个目录下放模型定义：

- `mlp.py`：不使用边结构，只看节点特征
- `gcn.py`：经典 GCN
- `gat.py`：带注意力机制的 GAT
- `graphsage.py`：GraphSAGE 邻域聚合模型
- `__init__.py`：统一模型工厂 `build_model(config, dataset)`

训练引擎不会直接写死某个模型，而是统一调用 `build_model()`。

---

### 4.5 `src/engine.py`

这是整个项目的核心执行模块，负责：

- 自动选择设备
- 训练一个 epoch
- 计算 `train / val / test` 上的指标
- 基于验证集保存最优 checkpoint
- 最终加载最佳权重做测试
- 保存日志、图像和 summary

在加入消融实验后，`engine.py` 还负责：

- 按 `config.edge_perturbation` 决定是否打乱图结构
- 区分正常实验与 degree-shuffle 实验的输出文件名
- 避免真实图结果与消融结果互相覆盖

例如会分别生成：

- `Cora_gcn_run0.json`
- `Cora_gcn_degree-shuffle_run0.json`

---

### 4.6 `src/utils.py`

负责通用工具：

- 随机种子设置
- 输出目录创建
- 分类指标计算
- JSON 保存
- Loss 曲线保存
- t-SNE 保存
- 混淆矩阵保存

---

### 4.7 `scripts/aggregate_results.py`

这个脚本会读取 `outputs/logs/*.json`，然后自动生成：

- `outputs/tables/all_runs_detailed.csv`
- `outputs/tables/comparison_summary.csv`
- `outputs/tables/comparison_accuracy_pivot.csv`
- `outputs/tables/comparison_macro_f1_pivot.csv`

在加入消融实验后，这个脚本也会把 `edge_perturbation` 作为汇总维度，因此总表中可以同时区分：

- `gcn`
- `gcn (degree-shuffle)`

---

## 5. 代码是如何互相调用的

```text
命令行
  -> run.py
     -> parse_args() in src/config.py
     -> run_experiment(config) in src/engine.py
        -> ensure_dirs() in src/utils.py
        -> single_run(config, run_idx)
           -> set_seed() in src/utils.py
           -> load_planetoid_dataset() in src/data.py
           -> degree_preserving_edge_shuffle() in src/data.py  # 当启用消融时
           -> get_mask() in src/data.py
           -> build_model() in src/models/__init__.py
              -> MLPNet / GCNNet / GATNet / GraphSAGENet
           -> train_one_epoch()
           -> evaluate()
              -> classification_metrics() in src/utils.py
           -> save_loss_curve() / save_tsne_plot() / save_confusion_matrix()
           -> save_json()
        -> summarize_runs()
```

一句话概括：

- `run.py` 负责启动
- `config.py` 负责参数
- `data.py` 负责数据和拓扑扰动
- `models/` 负责模型结构
- `engine.py` 负责训练和评估
- `utils.py` 负责保存结果
- `aggregate_results.py` 负责把日志整理成报告可用表格

---

## 6. 如何运行实验

### 6.1 单个实验

```bash
python run.py --model gcn --dataset Cora --runs 5
```

```bash
python run.py --model gat --dataset CiteSeer --runs 5
```

```bash
python run.py --model graphsage --dataset Cora --runs 5
```

显式使用 GPU：

```bash
python run.py --model gcn --dataset Cora --runs 5 --device cuda
```

---

### 6.2 主实验：四模型完整对比

运行 `Cora`：

```bash
scripts\run_cora_all.bat
```

运行 `CiteSeer`：

```bash
scripts\run_citeseer_all.bat
```

一次性跑完：

```bash
scripts\run_repeat_experiments.bat
```

---

### 6.3 拓扑消融实验：Degree-Preserving Edge Shuffle

运行：

```bash
scripts\run_edge_shuffle_ablation.bat
```

或者手动运行：

```bash
python run.py --model gcn --dataset Cora --runs 5 --edge-perturbation degree-shuffle --edge-swap-ratio 1.0
```

这个实验比较的是：

- `GCN + Real Graph`
- `GCN + Degree-Preserving Shuffled Graph`

其目的是验证：

> 图结构信息是否是真正有效的结构先验，而不是装饰性输入。

---

## 7. 当前实验结果的主要结论

基于当前汇总结果，可以得到以下结论：

1. `MLP` 在 `Cora` 和 `CiteSeer` 上都显著弱于图模型，说明图拓扑信息对节点分类至关重要。
2. `GCN` 在精度与效率之间取得了最好的综合平衡，是非常强的经典基线。
3. `GAT` 在 `Cora` 上略优，但在 `CiteSeer` 上并未稳定超过 `GCN`，且训练耗时明显更高。
4. `GraphSAGE` 表现稳定，整体位于 `GCN/GAT` 与 `MLP` 之间。
5. **degree-preserving edge shuffle 消融结果非常明显**：
   - `Cora` 上 `GCN` 从 `0.8190` 降到 `0.4098`
   - `CiteSeer` 上 `GCN` 从 `0.7156` 降到 `0.4050`

这说明：

> GCN 的性能提升来自真实拓扑，而不是来自模型形式本身。

---

## 8. 结果保存在什么位置

### 8.1 汇总表

目录：

```text
outputs/tables/
```

关键文件：

- `comparison_summary.csv`
- `comparison_accuracy_pivot.csv`
- `comparison_macro_f1_pivot.csv`
- `all_runs_detailed.csv`

---

### 8.2 单实验 summary

目录：

```text
results/
```

例如：

- `Cora_gcn_summary.csv`
- `Cora_gcn_degree-shuffle_summary.csv`
- `CiteSeer_gcn_summary.csv`
- `CiteSeer_gcn_degree-shuffle_summary.csv`

---

### 8.3 原始日志

目录：

```text
outputs/logs/
```

每个 JSON 日志包含：

- 配置参数
- 每轮训练 loss
- 最终指标
- 最佳 epoch
- seed
- 每个 epoch 平均耗时

---

### 8.4 论文插图

目录：

```text
outputs/paper_figures/
```

其中：

- `figure1_loss_ablation_panel.png`
- `figure2_tsne_ablation_panel.png`

是已经合成好的论文图。

如果想在 Word 中自己做 `2×2` 无边框表格排版，可以使用：

```text
outputs/paper_figures/matrix_grid_panels/
```

这里已经拆好了四张面板图，便于手工插入：

- `Cora (Real)`
- `Cora (Shuffled)`
- `CiteSeer (Real)`
- `CiteSeer (Shuffled)`

---

## 9. 建议上传到 GitHub 的内容

建议上传：

- 源码：`src/`, `run.py`
- 脚本：`scripts/`
- 文档：`README.md`, `docs/`, `requirements.txt`
- 汇总结果：`outputs/tables/`
- 单实验结果：`results/`
- 论文插图：`outputs/paper_figures/`
- 精选日志：`outputs/selected_logs/`

不建议上传：

- 所有 checkpoint
- 所有逐 run 原始日志
- 所有预测文件
- 大量重复的原始图像

---

## 10. 推荐阅读顺序

建议按下面顺序看代码：

1. `run.py`
2. `src/config.py`
3. `src/data.py`
4. `src/models/__init__.py`
5. `src/models/mlp.py`
6. `src/models/gcn.py`
7. `src/models/gat.py`
8. `src/models/graphsage.py`
9. `src/engine.py`
10. `src/utils.py`
11. `scripts/aggregate_results.py`
12. `scripts/run_edge_shuffle_ablation.bat`

---

## 11. 环境配置

推荐环境：

- Python `3.10`
- PyTorch `2.5.1`
- PyTorch Geometric 对应兼容版本
- CUDA `12.4`（可选）

安装依赖：

```bash
pip install -r requirements.txt
```

---

## 12. 总结

本项目的核心目标不是单纯实现某一个 GNN，而是构建一个**可复现、可扩展、可对比、可写报告**的经典图神经网络实验框架。

如果你想快速记住整个项目的结构，可以记住这句话：

> `run.py` 负责启动实验，`src/` 负责核心逻辑，`outputs/` 保存结果，`scripts/` 负责批量运行和汇总。

而在当前版本中，这个框架已经进一步扩展到：

> 不仅能比较不同 GNN，还能通过 **degree-preserving edge shuffle** 对图拓扑依赖进行消融验证。
