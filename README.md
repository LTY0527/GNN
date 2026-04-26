# 经典图神经网络节点分类对比实验

本项目用于完成《研究方法与前沿》课程期末课题：**经典图神经网络模型对比——节点分类任务**。  
实验围绕两个经典引文网络数据集 `Cora` 和 `CiteSeer` 展开，比较以下四类模型在节点分类任务上的表现：

- `MLP`
- `GCN`
- `GAT`
- `GraphSAGE`

项目不仅实现了模型训练与评估流程，还补充了较规范的实验设置，包括：

- 多次重复实验与均值/标准差统计
- 基于验证集的最优模型选取
- 最优 checkpoint 保存与加载
- Loss 曲线保存
- t-SNE 节点表征可视化
- 混淆矩阵输出
- 跨模型、跨数据集的结果汇总表生成

---

## 1. 这个项目在做什么

图神经网络（Graph Neural Network, GNN）适用于带有拓扑结构的数据。在本项目中，每个节点代表一篇论文，每条边代表论文之间的引用关系，节点的类别表示论文所属主题。我们的目标是：

1. 读取图数据集 `Cora` / `CiteSeer`
2. 训练不同模型完成节点分类
3. 比较不同模型的分类性能与训练耗时
4. 分析图结构信息、注意力机制等因素对结果的影响

这里的核心对比问题有两个：

- **图拓扑是否重要**：为什么只看节点特征的 `MLP` 明显弱于 `GCN/GAT/GraphSAGE`
- **注意力机制是否值得**：`GAT` 相比 `GCN` 是否带来了更高精度，以及它是否值得额外的时间开销

---

## 2. 当前项目包含哪些内容

- 一个统一的实验入口 `run.py`
- 一个集中管理超参数和命令行参数的配置模块
- 一个负责数据集加载与 mask 处理的数据模块
- 四个模型定义：`MLP`、`GCN`、`GAT`、`GraphSAGE`
- 一个训练与评估引擎，负责训练循环、验证集选优、测试集评估
- 一个工具模块，负责日志保存、图像保存、随机种子设置等
- 一组批处理脚本，用于快速运行完整实验
- 一个结果汇总脚本，用于将多个实验日志自动整理成对比表格

---

## 3. 项目目录结构

```text
.
|-- data/                         # 数据集缓存目录
|-- docs/                         # 课程说明、作业文档等
|-- outputs/
|   |-- checkpoints/             # 最优模型权重
|   |-- figures/                 # Loss 曲线、t-SNE、混淆矩阵
|   |-- logs/                    # 每次 run 的详细 JSON 日志
|   |-- predictions/             # 节点预测结果
|   `-- tables/                  # 汇总后的 CSV 对比表
|-- results/                     # 单模型单数据集 summary 结果
|-- scripts/
|   |-- run_cora_all.bat         # 批量运行 Cora 上四个模型
|   |-- run_citeseer_all.bat     # 批量运行 CiteSeer 上四个模型
|   |-- run_repeat_experiments.bat
|   |                              # 一次性跑完两数据集四模型
|   `-- aggregate_results.py     # 汇总 outputs/logs 为对比表
|-- src/
|   |-- models/
|   |   |-- mlp.py               # MLP 模型
|   |   |-- gcn.py               # GCN 模型
|   |   |-- gat.py               # GAT 模型
|   |   |-- graphsage.py         # GraphSAGE 模型
|   |   `-- __init__.py          # 模型工厂 build_model()
|   |-- config.py                # 参数配置与 argparse
|   |-- data.py                  # 数据加载与 mask 处理
|   |-- engine.py                # 训练、验证、测试、日志保存
|   |-- utils.py                 # 工具函数
|   `-- __init__.py
|-- .gitignore
|-- README.md
|-- requirements.txt
`-- run.py                       # 主程序入口
```

---

## 4. 各个代码文件分别做什么

### 4.1 `run.py`

这是整个项目的统一入口。职责很简单：

1. 调用 `src/config.py` 中的 `parse_args()`
2. 获得实验配置 `ExperimentConfig`
3. 调用 `src/engine.py` 中的 `run_experiment(config)` 启动完整实验

也就是说，运行下面这条命令时：

```bash
python run.py --model gcn --dataset Cora --runs 5
```

真正做事的是 `src/` 中的各个模块，`run.py` 只是负责把它们串起来。

---

### 4.2 `src/config.py`

这个文件负责管理实验参数，包括：

- 选择模型：`mlp / gcn / gat / graphsage`
- 选择数据集：`Cora / CiteSeer / PubMed`
- 训练轮数：`epochs`
- 重复次数：`runs`
- 学习率、dropout、隐藏层维度等超参数
- 设备选择：`cpu / cuda / auto`
- 是否保存 Loss 曲线、t-SNE、混淆矩阵等

核心作用是把命令行参数转换成一个统一的配置对象 `ExperimentConfig`，后续所有模块都通过这个对象读取实验设置。

---

### 4.3 `src/data.py`

这个文件负责图数据的读取与划分处理。

主要功能：

- 使用 `PyTorch Geometric` 的 `Planetoid` 数据集接口加载 `Cora` / `CiteSeer`
- 对节点特征做 `NormalizeFeatures()`
- 兼容 `1D mask` 和 `2D mask`

这里尤其重要的一点是：某些数据划分方式（如 `geom-gcn`）下，`train_mask / val_mask / test_mask` 可能不是一维向量，而是二维矩阵。  
因此项目中单独实现了 `get_mask()`，用于根据 `split_index` 正确取出某一列 mask，避免训练和测试时直接报错。

---

### 4.4 `src/models/`

这个目录下放的是模型定义。

#### `mlp.py`

定义一个不使用图结构的多层感知机模型。它只读取节点特征 `x`，不使用 `edge_index`。  
因此它是本实验中“只看属性、不看拓扑”的对照组。

#### `gcn.py`

定义经典 `GCN` 模型，通过图卷积将邻居节点的信息聚合到当前节点表征中。  
这是最典型、最基础的图神经网络基线。

#### `gat.py`

定义 `GAT` 模型。与 `GCN` 不同，`GAT` 使用注意力机制对邻居赋予不同权重，不同邻居对当前节点的重要性可以不同。  
因此它通常有更强表达能力，但训练成本也更高。

#### `graphsage.py`

定义 `GraphSAGE` 模型。它同样进行邻域聚合，但采用的是另一种聚合思想，在很多场景下兼顾效果与效率。

#### `__init__.py`

这是模型工厂。它对外提供统一接口：

```python
build_model(config, dataset)
```

根据 `config.model` 自动实例化对应模型。  
这样训练引擎就不需要关心“当前是 GCN 还是 GAT”，只要统一调用 `build_model()` 即可。

---

### 4.5 `src/engine.py`

这是整个项目最核心的文件，负责把“数据、模型、训练、评估、输出”真正组织起来。

它主要完成以下工作：

#### 1. 设备选择

通过 `resolve_device()` 自动判断：

- 如果用户指定 `cuda` 且 GPU 可用，就使用 GPU
- 如果用户指定 `cuda` 但 GPU 不可用，就自动回退到 CPU
- 如果用户使用 `auto`，则自动选择可用设备

#### 2. 训练一个 epoch

`train_one_epoch()` 完成一次前向传播、损失计算、反向传播和参数更新。

#### 3. 评估模型

`evaluate()` 会在 `train / val / test` 三个划分上同时计算：

- `loss`
- `accuracy`
- `macro_f1`

同时还会返回：

- 节点预测结果 `preds`
- 模型输出 `logits`
- 隐藏层表征 `embeddings`

这些结果会被后续的图像保存和日志记录使用。

#### 4. 基于验证集选最优模型

`single_run()` 中最关键的逻辑是：

- 每训练一个 epoch，就在验证集上评估一次
- 如果当前 `val_accuracy` 更高，或者在 `val_accuracy` 相同的情况下 `val_loss` 更低，就更新“最佳模型”
- 将最佳权重保存到 `outputs/checkpoints/`
- 训练结束后，不直接用最后一轮参数测试，而是重新加载最佳 checkpoint 再做测试

这一点对于课程实验非常重要，因为它比“直接用最后一轮参数”更规范，也更符合标准实验流程。

#### 5. 保存实验结果

每次 run 结束后，`engine.py` 会保存：

- 每轮训练损失 `losses`
- 本次 run 的测试结果与验证结果
- 最佳 epoch
- 真实随机种子
- 平均每个 epoch 的训练耗时
- checkpoint 路径

并输出到：

- `outputs/logs/*.json`
- `outputs/figures/*.png`
- `outputs/predictions/*.csv`
- `results/*.csv`

---

### 4.6 `src/utils.py`

这个文件主要放通用工具函数，包括：

- `set_seed()`：固定随机种子，保证实验可复现
- `ensure_dirs()`：自动创建输出目录
- `classification_metrics()`：计算准确率和 `macro-F1`
- `save_json()`：保存日志
- `save_loss_curve()`：保存训练损失曲线
- `save_tsne_plot()`：保存 t-SNE 二维可视化
- `save_confusion_matrix()`：保存混淆矩阵图

这个模块本身不负责训练，但它为训练流程提供了大量基础支持。

---

### 4.7 `scripts/aggregate_results.py`

这个脚本用于读取 `outputs/logs/` 下每次运行生成的 JSON 日志，并自动汇总成：

- `all_runs_detailed.csv`
- `comparison_summary.csv`
- `comparison_accuracy_pivot.csv`
- `comparison_macro_f1_pivot.csv`

它的作用是把零散的 run 级别结果整理成适合直接写报告的表格。

---

## 5. 这些代码之间是怎么互相调用的

整个项目的调用链可以概括为：

```text
命令行
  -> run.py
     -> parse_args() in src/config.py
     -> run_experiment(config) in src/engine.py
        -> ensure_dirs() in src/utils.py
        -> single_run(config, run_idx)
           -> set_seed() in src/utils.py
           -> load_planetoid_dataset() in src/data.py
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

如果用一句更直白的话来概括，就是：

- `run.py` 负责启动
- `config.py` 负责收集参数
- `data.py` 负责拿数据
- `models/` 负责建模型
- `engine.py` 负责训练和评估
- `utils.py` 负责保存结果
- `scripts/aggregate_results.py` 负责把结果整理成报告可用的表

---

## 6. 推荐使用顺序

建议按以下顺序使用本项目：

1. 先安装依赖
2. 先跑单个模型确认环境无误
3. 再运行单个数据集上的四模型对比
4. 最后运行两数据集完整实验并汇总结果

---

## 7. 环境配置

建议使用独立 Python 环境，推荐：

- Python `3.10`
- PyTorch `2.5.1`
- PyTorch Geometric 对应兼容版本
- CUDA `12.4`（如果使用 GPU）

安装依赖：

```bash
pip install -r requirements.txt
```

当前 `requirements.txt` 给出的是主要 Python 包的基础要求：

- `torch`
- `torch-geometric`
- `scikit-learn`
- `matplotlib`
- `pandas`
- `numpy`

如果你在 Windows + CUDA 环境下安装 `PyG` 失败，通常需要手动匹配与 `PyTorch` 对应的 wheel 版本。

---

## 8. 快速开始

### 8.1 运行单个实验

例如在 `Cora` 上运行 `GCN`：

```bash
python run.py --model gcn --dataset Cora --runs 5 --save-curve
```

例如在 `CiteSeer` 上运行 `GAT`：

```bash
python run.py --model gat --dataset CiteSeer --runs 5 --save-curve
```

例如运行 `GraphSAGE`：

```bash
python run.py --model graphsage --dataset Cora --runs 5 --save-curve
```

如果你希望显式使用 GPU：

```bash
python run.py --model gcn --dataset Cora --runs 5 --device cuda
```

如果不指定，默认是：

```bash
--device auto
```

即自动判断是否有可用 GPU。

---

### 8.2 批量运行单个数据集上的四模型

运行 `Cora`：

```bash
scripts\run_cora_all.bat
```

运行 `CiteSeer`：

```bash
scripts\run_citeseer_all.bat
```

---

### 8.3 一次性跑完完整对比实验

```bash
scripts\run_repeat_experiments.bat
```

这个脚本会自动完成：

- `Cora` 上四模型实验
- `CiteSeer` 上四模型实验
- 多次重复运行
- 自动生成对比 CSV 表

---

## 9. 结果会保存到哪里

### 9.1 详细日志

保存在：

```text
outputs/logs/
```

每个 JSON 文件记录：

- 配置参数
- 每轮 loss
- 最终指标
- 最佳 epoch
- seed
- 平均每个 epoch 耗时

### 9.2 图像结果

保存在：

```text
outputs/figures/
```

包括：

- Loss 曲线
- t-SNE 聚类图
- 混淆矩阵

### 9.3 汇总表格

保存在：

```text
outputs/tables/
```

关键文件包括：

- `comparison_summary.csv`：总汇总表
- `comparison_accuracy_pivot.csv`：Accuracy 透视表
- `comparison_macro_f1_pivot.csv`：Macro-F1 透视表
- `all_runs_detailed.csv`：每次运行的详细结果

---

## 10. 如何理解当前实验结果

根据当前实验结果可以得到几个直接结论：

- `MLP` 在两个数据集上都明显最差，说明图结构信息非常关键
- `GCN` 在精度和效率之间取得了最好平衡，是很强的基线模型
- `GAT` 在 `Cora` 上略优，但耗时远高于 `GCN`
- `GraphSAGE` 效果稳定，整体表现位于 `GCN/GAT` 与 `MLP` 之间

也就是说，本项目不仅是在“跑模型”，而是在用规范实验流程回答两个研究问题：

1. 图拓扑到底有没有价值
2. 更复杂的注意力机制是否值得额外开销

---

## 11. 推荐阅读代码顺序

如果你第一次看这个项目，建议按下面顺序阅读：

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

这样会比较容易理解整个项目是如何从“读取命令”一步步走到“生成最终实验表格”的。

---

## 12. 当前项目的特点

相较于只完成基础训练代码的课程作业仓库，本项目的特点在于：

- 不只比较单次结果，而是做多次重复实验
- 不只看 Accuracy，还同时统计 `Macro-F1`
- 不只保存最终分数，还保存训练曲线和可视化结果
- 不直接使用最后一轮参数，而是基于验证集选择最优模型
- 在基础模型之外加入 `GraphSAGE` 作为扩展比较对象

因此，这个项目既可以作为课程作业代码仓库，也可以作为一个小型、规范的图神经网络实验模板。

---

## 13. 后续可扩展方向

如果后续继续完善，本项目还可以扩展：

- 增加 `PubMed` 数据集
- 增加更多评价指标
- 加入超参数搜索
- 保存更精细的训练过程日志
- 自动生成论文/报告中的表格与图片
- 引入更多图神经网络模型进行拓展比较

---

## 14. 依赖文件

依赖列表见 [requirements.txt](/e:/Code/gnn_course_final/requirements.txt:1)。

---

## 15. 总结

本项目的核心目标不是单纯实现某一个 GNN 模型，而是构建一个**可复现、可扩展、可对比**的经典图神经网络实验框架。  
如果你希望快速理解这个仓库，可以记住一句话：

> `run.py` 启动实验，`src/` 负责核心逻辑，`outputs/` 保存结果，`scripts/` 负责批量运行和汇总。

这也是整个项目最重要的结构逻辑。
