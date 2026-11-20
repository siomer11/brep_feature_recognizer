# B-Rep 加工特征识别系统 (`brep_feature_recognizer`)

实例分割、阶段诊断和人工标注入口见 [实例分割实验与标注指南](docs/实例分割实验与标注指南.md)。以下 97.99% 成绩对应既有逐面语义模型。边界模型与查询模型的实验结果见指南。

Query 掩码、孔几何证据融合及孔子类监督的 CLI、网页与实验入口见 [统一加工特征识别](docs/统一加工特征识别.md)。

只识别孔时，运行 `python web_25class.py --model-variant hole --port 8082`。孔专用模式按六类建议加工方法组织十二种孔几何类型，支持装配体逐实体识别和内螺纹几何判定。详见 [孔特征专用识别](docs/孔特征专用识别.md)。

## 四个入口

| 入口 | 本地命令 | 数据与权重 |
| --- | --- | --- |
| 通用加工特征 | `python web_25class.py --model-variant query --ckpt QUERY.pt --port 8081` | 使用对应的训练权重。可用 `semantic`、`boundary` 和各自的权重复现实验基线。 |
| 孔特征 | `python web_25class.py --model-variant hole --port 8082` | 使用 B-Rep 几何判据，上传 STEP 即可分析。 |
| 统一加工特征 | `python web_25class.py --model-variant unified --ckpt UNIFIED.pt --port 8083` | 用统一训练入口生成权重，也支持加载已有 Query 权重进入兼容模式。 |
| 标注工作台 | `python web_25class.py --model-variant query --ckpt QUERY.pt --port 8084` | 先用 `scripts/prepare_industrial.py --sources` 生成本地队列。网页也可直接上传单件 STEP。 |

仓库提供源码、网页、测试、文档和参数化 STEP 样本。工业 STEP、人工标注、第三方基准数据、模型权重与运行产物在各自的本地目录管理。训练方法和权重路径见各入口文档。四个 Git 标签记录当前快照中的入口。[成果总结及后续优化任务](docs/后续优化计划.prompt.txt)

本项目面向 B-Rep（边界表示）CAD 模型，自动逐面识别加工特征（孔、通槽、盲腔、阶梯、倒角、圆角、O 型圈环槽等）。当前保留的是**准确性最高的 MFCAD++ full3000 版本**：

- 模型：五路特征融合的 `TransferRecognizer`（25 类，基于 GAT + 拓扑偏置 Transformer backbone）。
- 权重：`checkpoints/mfcadpp_full3000_best.pt`。
- 在 MFCAD++ 官方独立 test（8,764 面，全程未参与训练/选优）：**Face Acc 0.9799 / Macro-F1 0.9700**。

## 核心技术亮点

1. **四路旋转不变前处理（严格保证 SO(3) 不变性，L2 < 1e-5）**：
   - 回转轴感知的防退化确定性 LRF（`AxisStabilizedLRFBuilder`）：解析回转轴定向 + 拓扑加权质心锚定，消除圆柱/圆锥/圆环面的方向退化。
   - 双半球 Fibonacci FoV + 孔轴向-径向截面探针（`HybridFoVProber`）：确定性 UV 裁剪曲面射线求交，输出 64 射线视野与 64 维截面探针。
   - 内外边界环拓扑谱 + LRF-UV 微分几何网格：分离 `OuterWire`/`InnerWires`，算凹凸比例、同心度与局部微分场。
   - 虚拟共轴/同心语义边（`CoaxialEnhancedAAGBuilder`）：物理共边之外构建跨跳共轴边，解决半圆柱分裂面与多级阶梯孔长距关联问题。
2. **属性邻接图 + GAT + 拓扑偏置 Transformer**：面为节点、邻接为边（16 维边特征），3 层 GAT 消息传递 + 4 层 Transformer 编码，输出 256 维面 token。
3. **五路融合分类头**：拼接 gat 256 + face_context 256 + geo 32 + loop_lrf 36 + probe 64（共 644 维），经 LayerNorm MLP 输出 25 类。

## 环境搭建

```powershell
conda create -n brepfr python=3.11 -y
conda activate brepfr
conda install -c conda-forge pythonocc-core -y      # pythonOCC 必须用 conda
pip install torch --index-url https://download.pytorch.org/whl/cu124  # 按 GPU 选 CUDA
pip install torch-geometric faiss-cpu numpy scipy pyyaml pytest
```

## 快速运行

### 1. 命令行单 STEP 推理
```powershell
python scripts/infer_step_mfcadpp.py --input <你的零件.step>
python scripts/infer_step_mfcadpp.py --input <零件.step> --output outputs/xxx_result.json
```
默认加载 `mfcadpp_full3000_best.pt`，输出每面的中/英文类别、置信度与按类面数统计。

### 2. 网页上传 + 3D 上色
```powershell
python web_25class.py            # 默认 http://127.0.0.1:8081
```
浏览器打开后拖入 `.step/.stp`，三维视图按预测类别给每面上色，可旋转缩放、点面查看结果。

### 3. 复现训练 / 评估（MFCAD++ 官方划分）
```powershell
# 冒烟档（约 2 分钟，验证管线）
python scripts/evaluate_mfcadpp.py --train_parts 120 --val_parts 40 --test_parts 60 --epochs 30 --tag smoke
# 完整 full3000（约 97 分钟，复现最佳模型）
python scripts/evaluate_mfcadpp.py --train_parts 3000 --val_parts 150 --test_parts 300 --epochs 80 --tag full3000
```
训练时若存在 `checkpoints/cadcl_aligned.pt` 会加载其作为 backbone 初始化；报告写 `outputs/mfcadpp_<tag>_report.json`，最佳权重存 `checkpoints/`。

## 目录结构

```
brep_feature_recognizer/
├── web_25class.py            # 网页 3D 推理入口
├── requirements.txt
├── src/
│   ├── parsing/    # step_parser, lrf_builder, fov_raycaster, face_tokenizer
│   ├── encoding/   # aag_builder, brep_gat, dfs_linearizer, transformer_encoder
│   ├── dataset/    # public_benchmarks（25 类解析）, step_generator（测试夹具）
│   └── utils/      # geo_utils, logger, taxonomy
├── scripts/        # evaluate_mfcadpp（训练/评估）, infer_step_mfcadpp（推理）
├── tests/          # conftest, test_parser, test_lrf, test_infer_full3000
├── checkpoints/    # mfcadpp_full3000_best.pt, cadcl_aligned.pt
├── data/
│   ├── external_benchmarks/  # MFCAD++/MFCAD/AAGNet 数据集
│   └── synthetic_steps/      # 合成演示零件
└── outputs/        # mfcadpp_full3000_report.json
```

## 测试

```powershell
python -m pytest tests -v
```
覆盖 STEP 解析、LRF/前处理旋转不变性，以及 full3000 权重加载与 25 类推理冒烟检查。
