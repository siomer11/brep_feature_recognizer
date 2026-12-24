# B-Rep 加工特征实例识别与复杂孔几何复核

从 STEP 提取 B-Rep 面和实体归属，在面邻接图上预测加工特征实例，再用孔壁、开口、截面和材料证据复核复杂孔。工作台提供原始查询掩码、孔几何候选、证据面定位和 JSON 导出。查询和几何结果各自保留来源，孔尺寸来自 B-Rep 测量。

## Windows 桌面应用

### v1.0 评估准备

按[预登记协议](docs/v1评估协议.md)复核。当前默认 18k。独立公开 1,000 件已有[历史统计](docs/非孔候选复判与独立验收.md)，24k 同批结果、第三批和独立真实件仍待验收。表中 F1、PQ 单位为 %。

| 模型 | 错分 | 完全漏检 | 18 类 F1@0.5 | 精确 F1 | PQ | 孔 F1@0.5 |
|---|---:|---:|---:|---:|---:|---:|
| 18k | 78 | 34 | 97.20 | 95.54 | 96.37 | 97.93 |
| 24k | 待评 | — | — | — | — | — |
| 阶梯增强 | 65 | 22 | 97.77 | 96.29 | 97.03 | 97.93 |
| 综合候选 | 56 | 4 | 98.24 | 97.07 | 97.66 | 97.96 |

在仓库根目录运行。工业原型清单依赖 industrial-single-100-v1 和 industrial-thinwall-prototypes-10-v1 两个目录，后者只需 TW-01、TW-03。已有锁定包时沿用原始字节。保管人另存打印的摘要，标注员仅接收 pilot.zip，试点后再发 extension.zip。

```powershell
python scripts/blind_v1.py outputs/blind
python desktop.py --blind B01.step
python scripts/blind_v1.py outputs/blind --compare A B --pilot --sha256 $rosterSha
```

A、B 是各自草稿和 time.csv 所在目录。40 件齐备后去掉 --pilot。冲突表供仲裁使用。正式工业清单沿用 splits.test 结构，40 行各含 part_id、step_path、step_sha256、label_path、label_sha256，路径相对清单的 path_base。正式标签需绑定 STEP、review_confirmed=true 并通过逐面完整性校验。

先核齐本机 outputs、原冻结集、前两批清单和其他历史归档。保管人只执行一次封存命令，可重复提供 --history 目录。使用工作目录外另存的 SHA-256 核对各输入。四模型命令默认只跑第二批公开集，24k 路径与摘要取自既有独立复核预登记。每次用新输出目录。

```powershell
python scripts/freeze_candidate_holdout.py outputs/v1/third --third --history $archiveDir
python scripts/evaluate_v1.py outputs/v1/baseline --public-sha $publicSha --model24 $model24 --sha24 $sha24
```

最终联合验收在第二条命令换新目录后追加 `--industrial $industrialManifest $industrialSha --third outputs/v1/third/manifest.json $thirdSha --accept-once`。第三批目录以独占方式创建 v1-started.json，跨输出目录阻止重复计分。保管人须管理副本与写权限。保留 registration.json、table.json、public_checks.json 以及分模型计时和错例。追加 --require-targets 可使公开目标未达时退出码为 1。

用 `python scripts/infer_step_mfcadpp.py --input part.step` 走默认 18k，追加 `--studio candidates` 走综合候选。Windows 打包后，固定第二批覆盖五种动作的十个 ID，运行 `python scripts/verify_v1_parity.py BRepStudio.exe outputs/v1/parity.json @ids`，分别比较默认和综合候选的命令行输出、网页上传处理和独立版工作进程。

### 桌面使用

[VP-01 板件实验版](outputs/desktop/plate-20261224/BRepStudio/BRepStudio.exe) 可从「示例 → 轴向板件 · 六工位 VP-01」打开参考件。网页运行 `python web_25class.py --model-variant plate`。板件专用网络在本件 146 道操作上逐面与细类全部匹配。详见[九阶段交互对照](outputs/vp01_20261223/review.html)和[验证边界及复现方法](docs/VP-01板件识别与逐阶段复核.md)。

[综合候选实验版及独立验收](docs/非孔候选复判与独立验收.md)已覆盖槽、型腔、台阶和倒角共 18 个子类。桌面选择「综合候选 · 实验」并按 F5，网页使用 `python web_25class.py --feature-candidates`。独立测试错分从 78 次降到 56 次，尚未达到减半目标。默认模型保持 18k。

直接运行 [BRepStudio.exe](outputs/desktop/single-window/BRepStudio/BRepStudio.exe)，保持同目录的 `_internal` 文件夹完整。程序使用 PySide6 原生窗口和 C++ 三维视图，本地调用识别引擎。独立版无需启动服务器、浏览器或 Conda。

启动后会自动识别阶梯孔示例。按 Ctrl+O 打开零件，切换「识别实例」与「孔候选」，点选三维面查看证据，按 Ctrl+S 导出 JSON。默认使用 18k 冻结权重。可切换到阶梯增强实验模型或仅孔几何，按 F5 重新识别。详见[桌面工作台使用及打包说明](docs/桌面工作台.md)。

![B-Rep Studio 桌面工作台中的阶梯孔示例](docs/BRepStudio-single-agent.png)

「Agent 工作区」和「语义查询」共用右侧可折叠面板。选中孔候选后可直接问“选中孔的直径是多少？”，模型仍可旋转、剖切和选面。点「保存到项目」一次保存完整会话、STEP 副本、识别快照和证据。点击其他零件或历史版本的证据可临时预览，一键返回原件。默认离线规则问答，可选本机 Ollama。详见[工作区操作](docs/桌面工作台.md#保存分析记录与证据)。

「人工标注」支持三维选面、新建及拆并实例、调整类别、撤销和重做。草稿保存为独立的 `.draft.json`，可继续编辑或在「参考标注」里对照。草稿不参加正式评分。可查看[标注界面](docs/BRepStudio-single-editor.png)、[只读预览](docs/BRepStudio-single-preview.png)和[单窗口版验收记录](docs/单窗口版验收记录.md)。

源码运行需要在项目环境中安装桌面依赖，并准备 MSVC x64 和 Windows SDK。独立版保存在本机的 `outputs` 下，新检出项目后可用构建脚本生成。

```powershell
conda activate brepfr
python -m pip install -r requirements-desktop.txt
python scripts/build_desktop.py --renderer-only
python desktop.py
```

完整打包运行 `python scripts/build_desktop.py`，默认输出到 `outputs/desktop/BRepStudio`。若目标已存在，使用 `--dest` 指定新的输出目录。训练和批量评估继续使用原有脚本。

## 其他入口

初次接触项目，可在本地浏览器打开 [项目全流程图解](docs/原理学习网站/项目全流程图解.html)。从一个阶梯孔开始，逐步查看面图、神经网络、几何测量、阶梯错例、训练评估和源码入口。内置示例可离线操作。运行 `python scripts/build_flow_guide.py` 可生成便于分享的单文件版，保存在 `outputs/learn_brep/`。

### 原网页工作台（选用）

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
| 18k 非孔分项基线 | MFInstSeg 锁定测试 1,000 件，19 类、4,683 个真值实例 | F1@0.5 **97.08%**，PQ **96.19%**。首批聚焦矩形通阶梯与斜面通阶梯。[选类依据与复跑](docs/非孔工艺特征识别_18k公开基线.md) · [三维错例复核](outputs/nonhole_baseline_18k/baseline/review.html) |
| 通阶梯轮廓分类头 | MFInstSeg 开发验证 500 件，矩形与斜面通阶梯 307 个 | 两类 F1@0.5 **93.46% → 97.39%**，双向混淆 **15 → 3**。默认权重保持不变。[实验与复跑](docs/通阶梯轮廓与标注边界验证.md) · [三维复核](outputs/step_contour_20261214/ensemble/review.html) |
| 阶梯面集归属 | 同一开发验证集，五类阶梯 792 个、倒角 171 个 | 阶梯错拆 **4 → 0**，阶梯与倒角错归面 **3 → 0**，五类阶梯精确面集 F1 **97.28% → 98.29%**。[验证与复跑](docs/阶梯面集归属与截断复核.md) · [切换前后面集](outputs/step_ownership_20261214/review.html) |
| 同类阶梯分离与缺面恢复 | 同一开发验证集，500 件零件 | 同类错并 **2 → 0**，补回 **19 张面**。五类阶梯精确面集 F1 **98.29% → 99.24%**。[实验与复跑](docs/同类阶梯分离与缺面恢复.md) · [三维复核](outputs/step_completion_20261214/review.html) |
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
