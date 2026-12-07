# B-Rep 加工特征实例识别与复杂孔几何复核

从 STEP 提取 B-Rep 面和实体归属，在面邻接图上预测加工特征实例，再用孔壁、开口、截面和材料证据复核复杂孔。工作台提供原始查询掩码、孔几何候选、证据面定位和 JSON 导出。查询和几何结果各自保留来源，孔尺寸来自 B-Rep 测量。

## 运行工作台

```powershell
conda activate brepfr
python web_25class.py
```

打开 [本机工作台](http://127.0.0.1:8081/)，上传 `.step` 或 `.stp`。在「原始查询」和「孔几何候选」间切换，点选特征或面核对归属和尺寸，用「导出结果」保存证据。默认使用逐实体训练的 [18k 冻结候选权重](outputs/cad_4090_reports/weight_search_18000/best.pt)。此权重的工业实件验收仍待完成。

| 用途 | 命令 |
| --- | --- |
| 使用另一份 Unified 权重 | `python web_25class.py --ckpt PATH_TO_UNIFIED_PT` |
| 无权重的孔规则对照 | `python web_25class.py --model-variant hole` |
| 独立人工复核 | 按[实件复核教程](docs/独立实件孔复核.md)生成队列，再以 `--annotation-preview --annotation-manifest` 打开 |

权重和运行产物由本地目录管理。新检出代码后，可先用孔专用模式打开 `data/synthetic_steps/part_033.step`，或用 `--ckpt` 提供已准备的权重。`query`、`semantic` 和 `boundary` 继续用于[模型对照复现](docs/实例分割实验与标注指南.md)。[工艺语义与对话](docs/工艺语义与本地对话.md)记录选配的本地对话和 Agent 工作区。

## 技术路线

1. **通用实例识别。** 把 STEP 面映射到规范面 ID，建立物理邻接和共轴关系。在实体内使用 Query 预测实例类别和面集，按面集评估错拆、错并和识别准确率。
2. **复杂孔复核。** 独立检查孔壁、开口和材料隔断，区分相邻独立孔与相贯孔。按轴向段输出几何尺寸，把证据指回所属实体和规范面。
3. **同件对照。** 保留查询掩码和几何候选，对同一份 STEP 与人标比较实例结果。公开、参数化壳体和独立实件分别汇报。

## 主实验结果

| 实验 | 范围 | 结果与用途 |
| --- | --- | --- |
| 语义连通分量与 Query＋MAE | 官方 MFInstSeg，1,000 件锁定测试，三种子 | 实例 PQ **88.55% → 91.95%**，错拆率 **5.86% → 1.62%**，错并率 **3.32% → 3.56%**。[报告](outputs/official_final/test_summary.json) |
| 物理多尺度对照 | 参数化复杂壳体家族留出，三种子 | Query、Query＋几何、物理多尺度的孔 F1 分别为 **0.8271、0.8001、0.8660**。[报告说明](docs/工艺语义与本地对话.md#三种子锁定结果) |
| 18k 冻结候选 | 官方锁定集与困难参数化壳体分别测试 | 官方 PQ **0.9622**，困难壳体孔 F1 **0.9064**。[报告](outputs/cad_4090_reports/weight_search_18000/locked_summary.json) |
| 独立工业实件 | 按几何家族和使用记录锁定，由人工盲标 | 待完成独立复核。冻结的 18k 与 24k 使用相同测试集，与无权重孔规则同表比较。 |

[工业单体 100 件](docs/工业单体100件测试集.md)用于压力测试和演示。[MFCAD++ 逐面分类报告](docs/MFCAD++泛化验证报告.md)记录历史基线的 Face Acc **97.99%**。扩训、孔子类监督与其他实验见[实例分割实验与标注指南](docs/实例分割实验与标注指南.md)。

## 环境与复现

```powershell
conda create -n brepfr python=3.11 -y
conda activate brepfr
conda install -c conda-forge pythonocc-core -y
pip install -r requirements.txt
```

如需 GPU，按训练环境选择匹配的 PyTorch CUDA 构建。已核验的 Windows 环境使用 Python 3.11、pythonOCC 8.0.1.1 和 PyTorch 2.6.0+cu124。

```powershell
python scripts/infer_step_mfcadpp.py --input data/synthetic_steps/part_033.step `
  --model-variant unified --ckpt outputs/cad_4090_reports/weight_search_18000/best.pt `
  --output outputs/part_033_unified.json
python -X utf8 -m pytest tests -q
```

`src/parsing` 和 `src/encoding` 负责 STEP 前处理与建图，`src/instances` 负责训练、解码和评分，`src/holes` 负责孔规则证据，`src/semantics` 负责结果引用。复现命令和实验配置保存在 `scripts` 与 `docs`。
