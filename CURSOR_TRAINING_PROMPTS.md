# 浙肿 587 例首轮图像训练的 Cursor 分阶段提示词

把下面的提示词按顺序粘贴到远程 A6000 的 Cursor Agent。每一步都要求 Cursor 先执行检查，再停下来汇报。不要把所有提示词一次性发送。

## 使用边界

- 远程主机只使用 A6000 `10.28.0.131`。
- 单卡运行。当前阶段禁止申请或启动多卡。
- 所有新代码、缓存、日志、权重和报告放在 `~/escc_ai_first_training_20261202`。
- 现有项目 `~/embodied-nav` 及其 `code/VLN-CE` 目录、环境、缓存、进程和输出都不能修改、删除、移动或覆盖。
- 不使用 `rm -rf`，不执行系统级安装，不修改共享环境，不杀掉其他用户或其他项目进程。
- 如果需要安装包，先检查已有环境。优先创建独立环境，并先报告缺失包和预计占用空间。
- 当前任务分为两个连续子阶段。第一步先做浙肿 nCIT 587 例的图像-only 监督训练，第二步在图像链路通过后再接入 8–12 个治疗前临床变量。第一阶段不做 nCRT 与 nCIT 治疗效应推断，不宣称外部验证，不把训练结果写成临床结论。
- 主终点是逐例裁决的 `ypT0N0`。辅助终点是 `ypT0` 与 `ypN0`。`cM1` 保留在完整清单中，主训练与主时间验证排除 `cM1`。37 例非 R0 必须保留。
- 输入协议固定为保留 Z 轴约 5 mm 层厚、XY 平面统一到 1.0 mm、2.5D 三通道轴位输入、轴位平面内 3 mm 物理外扩、患者级 Attention-MIL。Z 轴不做 3 mm 插值，Z 轴 ±1 层只作为敏感性分析。不能把 Z 轴 5 mm 层误写成 3 mm 物理外扩。
- ResNet-18 必须保留 `layer4` 的空间特征图。主干的 `avgpool` 放到 Grad-CAM 所需的 layer4 之后，不能把已经池化的 512 维向量当作空间热图输入。
- 第一阶段使用主头权重 `1.0`、`ypT0` 和 `ypN0` 辅助头各 `0.25`，不加入单臂 OS 损失。四模式 SupCon 只使用独立 projection head，`lambda=0.05`，上限 `0.10`。
- 第二阶段需要保留临床融合前的 CT 患者级向量。图像-only 向量和 CT 加临床变量后的融合向量必须分开命名、分开保存，不能用融合后的向量冒充 CT 表征。
- 历史 `group` 只做溯源，不参与新训练划分。
- 术前时间白名单固定为 `baseline CT < treatment start < surgery`。术后 CT、化疗后胃镜和治疗启动后的变量不得进入第一阶段输入。
- 动态 CT、毒性、手术风险、无监督亚型、DANN、Causal Forest、DragonNet、文本对齐损失、DPO 和大规模 RCT 留作后续课题，本轮不得实现。

## Prompt 0：远程环境和现有项目保护检查

```text
你现在位于 A6000 远程主机。请只做只读检查，暂时不要修改任何文件，不要安装包，不要启动训练。

目标是确认新训练可以在独立目录运行，同时保护现有 embodied-nav 项目。

连接说明：以 Cursor 状态栏显示的 `SSH: 10.28.0.131` 作为主机身份依据。进入 LXD 容器后，主机名可能是 `songhaoxuan.lxd`，容器地址可能是 `10.151.147.76`，SSH 对端可能是 `127.0.0.1:22`。这些现象属于预期情况，不要因为容器内部看不到 `10.28.0.131` 就判定连错。只有 Cursor 状态栏不是 `SSH: 10.28.0.131` 时，才停止并报告主机错误。

请检查并只汇报以下内容：
1. 当前主机名、当前用户、当前工作目录。
2. `nvidia-smi` 中 A6000 的型号、显存、驱动、CUDA 版本、当前占用进程。
3. `~/embodied-nav` 和 `~/embodied-nav/code/VLN-CE` 是否存在，目录大小，最近修改时间，以及是否有正在运行的相关进程。
4. `~/escc_ai_first_training_20261202` 是否存在。若不存在，只创建这个目录及其 `data`、`cache`、`runs`、`reports`、`src`、`scripts` 子目录。若已存在，不删除任何内容。
5. 当前 Python、conda、PyTorch、torchvision、numpy、scikit-learn 和 NRRD 读取依赖的版本。只读取，不修改环境。
6. 独立目录所在文件系统的可用空间和 inode 使用情况。

禁止事项：
- 不要进入或修改 embodied-nav 内的代码。
- 不要 kill 任何进程。
- 不要删除缓存。
- 不要执行 pip install、conda install 或 apt install。
- 不要启动训练。

最后输出一份简短报告，并明确指出下一步缺什么信息或依赖。
```

## Prompt 1：上传代码和建立远程 manifest

```text
现在只处理代码和标签清单，不读取全部 NRRD，不启动训练。

请把本地项目中的首轮训练代码复制到远程独立目录 `~/escc_ai_first_training_20261202`，需要包括：
- `src/escc_ai/`
- `scripts/build_manifest.py`
- `scripts/qc_nrrd.py`
- `scripts/prepare_cache.py`
- `scripts/train_2p5d.py`
- `README.md`
- `requirements.txt`

请先检查复制后的文件哈希或文件列表，确认代码没有落入 `~/embodied-nav`。

然后检查远程是否已经存在以下数据和标签文件：
- `labels.csv`
- `data/nICT_zjcc_已脱敏/`
- 或其他包含 `001_img.nrrd` 和 `001_seg.nrrd` 的独立目录

如果数据或标签不在远程，不要伪造路径，不要直接启动 scp。请报告缺失项，并给出需要从本地上传的精确目标路径。

如果数据和标签已经存在，请先不要生成 manifest，先检查 `labels.csv` 是否包含代码要求的中文列名。特别核对：
- `脱敏ID`
- `新辅助治疗开始时间`
- `ypT_stage`
- `ypN_stage`
- `cM`
- `cN`
- `R0_resection` 或 `手术切缘（R0/R1）`
- `OS_status`、`OS`
- `PFS_status`、`PFS`
- `病例退缩分级（CAP）`
- `group`

如果列名不同，只列出差异，不要猜测映射，不要改原始标签。

额外核对以下首批数据状态：
- 患者 105 的 `BE=1`、`BI=0`、`BL=1` 冲突必须保留冲突状态，不能静默改成 pCR 或 non-pCR。
- 双向逐例比较 CAP 0 与 ypT0，分别登记差异方向并保留 `CAP_conflict`。CAP 缺失或未裁决时写 `NA`，禁止填 0。
- 23 例 `ypT0N+`、37 例非 R0 和 15 例 `cM1` 都必须能在派生清单中逐例追踪。
- 原始 `group` 只能写入溯源字段。
```

## Prompt 2：生成清单并做标签一致性审计

```text
现在可以在 `~/escc_ai_first_training_20261202` 内生成派生文件，但不能修改原始 Excel、原始 CSV、原始 NRRD，也不能修改 embodied-nav。

使用当前代码生成远程版 manifest，要求所有 `image_file`、`seg_file` 和 `cache_file` 都是 A6000 上真实存在或计划使用的绝对路径。

截止日期固定为 `2021-12-31`。按新辅助治疗开始时间建立：
- `development`：开始日期不晚于 2021-12-31
- `time_validation`：开始日期晚于 2021-12-31

历史 `group` 只保留为 `historical_group`，不得参与 split。

生成后执行严格审计并输出一个 JSON 和一个 CSV 报告，至少包括：
1. 总例数，development 和 time_validation 例数。
2. 每个 split 的 `cM1` 数量和排除后主分析数量。
3. 每个 split 的 `ypT0N0`、`ypT0`、`ypN0` 阳性数和阳性率。
4. 非 R0 数量，以及非 R0 是否仍在主分析清单中。
5. 缺失治疗开始日期、缺失 ypT 或 ypN、无法判定 R0、重复脱敏 ID、找不到图像或分割文件的数量。
6. 原始 `group` 与新 split 的交叉表，只用于发现历史分组和时间的关系，不把它用于模型。
7. 所有 15 例 `cM1` 的 ID 清单，以及确认它们仍在完整清单中。
8. 基线时间链条 `baseline CT < 新辅助治疗开始 < 手术` 的逐例检查结果。术后 CT、化疗后胃镜和治疗启动后的变量必须标记为不合格输入。
9. BE 与 T/N 组合不一致者、双向 CAP 0 与 ypT0 冲突者、`ypT0N+` 与非 R0 的冲突状态和纳入状态。
10. 如果原始标签同时存在 `BE`、`BI`、`BL`、`ypT_stage` 或 `ypN_stage`，建立逐例 label crosswalk，报告每个字段的定义、缺失率和冲突病例。严格主终点只能使用经过病理团队裁决的最终字段，不能根据字段名称自行推断等价关系。

硬性检查：
- `ypT0N0` 必须等于 `ypT_stage == 0 且 ypN_stage == 0`。
- `ypT0` 必须等于 `ypT_stage == 0`。
- `ypN0` 必须等于 `ypN_stage == 0`。
- `primary_eligible` 只能由 `cM != 1` 得到。
- 非 R0 只能作为字段保留，不能成为 `primary_eligible` 的排除条件。
- `cN` 缺失必须单独编码为缺失状态，不能填 0。
- CAP 缺失或冲突必须为 `NA`，不能填 0，也不能参与第一阶段主损失。
- 如果 `BE=1` 与 `BI/BL` 组合不一致，保留冲突状态并暂停自动纳入，直到病理裁决字段确定。

使用签字 CSV（patient_id,final_ypT_stage,final_ypN_stage,pathology_review_id）构建最终 manifest。BE/BI/BL 为 Excel 列坐标，对应术后总病理评估、ypT_stage、ypN_stage。比较 BE 与 (BI=0 且 BL=0)，并保留原始冲突。列出所请求 split 中待核对 ID，病理裁决和第零阶段验收通过后启动真实训练。
```

## Prompt 2A：治疗前临床变量字典和图像-only 到临床融合的接口

```text
在图像-only 训练前，先建立临床融合变量字典。此阶段不把任何新变量直接送进模型。

请从标签表和最终任务清单中列出全部候选治疗前变量，逐项给出：
- 原始列名
- 派生列名
- 单位或编码
- 允许的缺失值编码
- 是否在治疗启动前可获得
- 是否可能受治疗方案、手术或术后辅助治疗影响
- 是否允许进入 CT 加临床融合模型

最终只允许从已核验的治疗前变量中选择 8–12 个。不得为了凑够数量把治疗周期、是否手术、切缘、术后辅助治疗、术后并发症、术后病理或 OS/PFS 事件加入输入。

必须单独核查：
- cN 使用 0/1/2/3 单一有序线性项
- cN 缺失单独编码，不能填 0
- cT、肿瘤部位、长度、ECOG、合并症和器官功能只有在原始字段完整且时间点合格时才能进入
- 治疗年份可以作为预设时间变量，但不能与治疗启动后的变量混合
- 治疗方案、PD-1 药物、化疗周期等启动后或治疗决策后的字段不得进入第一阶段临床融合，除非另有预注册说明

输出：
1. `reports/clinical_feature_dictionary.csv`
2. `reports/clinical_feature_missingness.csv`
3. `reports/clinical_feature_leakage_review.csv`
4. 图像-only 阶段固定输入 `clinical_features=None`
5. 临床融合阶段固定输出 `fused_embedding`，同时保留原始 `ct_embedding_preclinical`

若无法确认某个变量的时间点或编码，标记为 `not_eligible`，不要猜测或自动填补。
```

## Prompt 3：NRRD 几何、HU 和期相代理质控

```text
现在只运行首轮影像质控，不生成缓存，不训练。

对 manifest 中全部 587 对 NRRD 逐例检查并输出：
1. 图像和 seg 的尺寸是否一致。
2. 图像和 seg 的 space、space directions、space origin 是否一致。
3. `spacing_x`、`spacing_y`、`spacing_z` 的分布、最小值、最大值、中位数和异常值。
4. 图像类型 `short` 与 `int` 的数量及其分层 HU 分布。
5. 空气、脂肪、肌肉和血池或主动脉的自动代理 HU 分布。优先使用稳定的解剖区域或 TotalSegmentator。若某个结构不可可靠分割，报告缺失率，不要用全图分位数冒充器官 HU。
6. 每例图像全局和 ROI 内的 p01、p50、p99、最小值、最大值。
7. seg 体积、肿瘤所在层数、连续层数、最大轴位面积和边界框尺寸。
8. seg 为空、只有一个体素、体积异常大、跨越非连续层、与图像不重叠或明显位于图像边缘的病例。
9. 通过主动脉或左心室血池 HU、肺实质 HU 和气道空气 HU 建立平扫与增强的代理判定，并报告不确定病例。这个判定只能作为质控字段，不能把代理结果直接当成真实期相标签。

10. 检查 seg.nrrd 是否带有 `inprogress` 或类似未完成标记。含有该标记的病例必须进入极值复核和双阅片清单，不能因为文件存在就自动 PASS。
11. 检查基线 CT 是否可能来自既往重采样。若无法确认 5 mm 是原始重建还是历史重采样，写入 `z_spacing_provenance=unknown`，不能在报告中表述为原始层厚。
12. 检查 CT、seg、患者标签和治疗时间的患者 ID 是否一一对应，禁止依赖文件排序对齐。

特别检查是否存在整批偏移：
- 气道空气是否接近 -1000 HU。
- 脂肪是否落在合理负值范围。
- 肌肉和血池是否整体偏移。
- `short` 与 `int` 是否有整批平移或尺度差异。

质控报告必须明确采用 7 步顺序：
1. 患者 ID、影像和 seg 配对。
2. 时间白名单和治疗前输入核查。
3. 图像与 seg 几何一致性。
4. short/int 与 HU 标尺审计。
5. CT 期相代理与解剖区域质量。
6. seg 极值、肿瘤层数、体积和 2D 3 mm 瘤周有效体素审计。
7. 随机可视化、双阅片和最终 PASS/REVIEW/EXCLUDE 裁决。

必须额外输出：
- `inprogress` 病例清单
- 可能的历史重采样病例清单
- short/int 分层的 HU 分布
- 2D 3 mm 瘤周被解剖排除后的有效体素占比
- 供后续 Grad-CAM 使用的 tumor core、3 mm ring 和 off-target 掩膜版本号

输出：
- `reports/qc_nrrd.csv`
- `reports/qc_summary.json`
- `reports/qc_hu_by_type.csv`
- 一份纯文本审计结论，列出 PASS、REVIEW、EXCLUDE 三类病例及排除理由。

在发现整批 HU 偏移、几何不一致或期相代理无法区分时，停止后续缓存，先汇报。
```

## Prompt 4：只做一例和小批量 preprocess smoke test

```text
只有在清单和 NRRD 质控通过后执行这一阶段。仍然不要启动正式训练。

从开发集随机选 1 例，再选 4 例覆盖不同肿瘤层数和不同图像类型，运行缓存构建 smoke test。

必须验证并记录：
1. NRRD 读取后数组方向和 shape 与 header 一致。
2. 影像与 seg 的 z、y、x 解释一致。
3. 轴位平面内 3 mm 外扩使用真实 `spacing_x` 和 `spacing_y`，不做 Z 轴 3 mm 宣称。
4. XY 平面先统一到 1.0 mm 物理间距。影像使用连续插值，seg 使用最近邻插值，Z 轴保持原始约 5 mm 层厚。
5. 对患者全部病灶层取轴向投影并在平面内外扩 3 mm，确定覆盖病灶的一个物理正方形框，最小边长 64 mm。所有切片共享中心、边长和缩放比例，输入框内 CT。质控旁路保存肿瘤核与同网格、按冻结解剖排除规则裁切的环。提供 anatomy_exclusion_file、anatomy_protocol，缺少时标记环不可评价。登记有序切片、框坐标、输入张量哈希和环有效比例。
6. crop 边界和边缘 padding 不产生空数组。
7. 三通道确实是相邻下层、中心层、相邻上层。z 轴边界处采用复制边界时要在报告中标出。
8. 主配置将 −1000 至 1000 HU 线性映射到 [−1, 1]。可预设开发集软组织窗对照（−160 至 240 HU，同输出范围），独立缓存目录，固定患者划分与种子。记录归一化后的分位数及层数超过上限的比例。
9. 每例切片数、输入 shape、有效体素比例和瘤周有效区域比例。
10. 另生成一份 Z 轴 ±1 层敏感性缓存或可复现的生成配置。它不能覆盖主缓存，也不能被误当成主分析输入。
11. 缓存可重新加载，dtype、shape 和患者 ID 一致。
12. 随机抽取至少 2 例保存三通道 PNG 或可视化图，检查肿瘤位置、crop 和 3 mm 瘤周范围。

如果发现 `spacing_xyz`、NRRD transpose、邻层顺序或 crop 逻辑有任何不确定，停止并报告，不要继续训练。
```

## Prompt 5：模型 smoke test 和反向传播

```text
现在只验证模型链路，不跑完整数据训练。

使用已经通过缓存检查的 4–8 例，完成一次 DataLoader、Attention-MIL、前向、损失、反向、梯度裁剪和 checkpoint 保存。

固定模型接口：
- 输入 `[B, S, 3, H, W]`
- `valid` mask 屏蔽 padding slice
- 输出 `ct_embedding_preclinical`、`attention`、`ypT0N0_logit`、`ypT0_logit`、`ypN0_logit`
- 保留 `layer4` feature map 供 Grad-CAM 使用，不能在 backbone 内提前执行 avgpool 后再尝试生成热图
- 预留可选的临床融合接口。图像-only 阶段必须保证 `clinical_features=None` 时结果与当前模型一致，临床融合阶段另输出 `fused_embedding`，不能覆盖 `ct_embedding_preclinical`
- 主损失为 ypT0N0 BCEWithLogitsLoss
- ypT0 和 ypN0 为辅助监督，权重分别记录在配置中
- 不加入 OS、PFS 或治疗启动后的任何辅助损失

执行以下检查：
1. 仅有效切片进入 ResNet。改变 padding 长度时，固定种子核对有效切片输出、梯度与 BN 统计。Grad-CAM 使用 layer4_patient_slice_indices 回映到患者和切片。
2. attention 每例在有效 slice 上求和为 1。
3. 三个输出长度均等于 batch size。
4. 主头和两个辅助头都有非零梯度。
5. 混合精度或 float16 不造成 NaN 或 Inf。若不稳定，先用 float32 完成 smoke test。
6. 如果启用 SupCon 消融，确认 projection head 独立存在，主头输出和 `ct_embedding_preclinical` 的接口没有被改写。
7. 保存的 checkpoint 包含模型版本、数据清单哈希、代码提交或文件哈希、随机种子、损失权重、输入协议和训练命令。
8. 使用固定 seed 重跑两次，确认输出 shape、患者顺序、`ct_embedding_preclinical` 和标签顺序稳定。

此阶段不比较模型优劣，不调阈值，不选择最佳 epoch。
```

## Prompt 6：首轮单卡训练

```text
只有在前 5 个阶段全部通过后，启动 A6000 单卡首轮训练。

训练约束：
- 只使用 A6000 一张卡。
- 患者级划分和患者级 batch，禁止切片级随机拆分。
- development 训练，time_validation 只做冻结验证。
- `cM1` 不进入主训练和主时间验证，但保留在完整清单和敏感性报告。
- 非 R0 保留在主分析。
- 不使用历史 `group` 做 split。
- 首轮图像-only 阶段不接入临床变量。图像链路通过后，再单独运行 CT 加 8–12 个治疗前临床变量的融合阶段。两阶段使用同一套患者清单和冻结接口。
- 首轮不做超参数搜索，不做多卡，不做 DANN，不做文本对齐，不做单臂 OS 损失，不做治疗效应交互。
- 首轮使用 --backbone-weights 指定本地 torchvision ResNet-18 权重，记录文件哈希。缺少权重时先准备权重；显式随机初始化对照使用 --no-freeze-early-stages。
- 首轮建议使用 3 个随机种子。先跑 seed 20261202 验证全流程，再依次跑两个预注册 seed。每个 seed 独立保存。
- 冻结预训练 conv1、bn1、layer1、layer2，核对冻结层 BN 的运行统计。默认后两阶段学习率 5e-5，MIL、投影与任务头 2e-4，记录两组实际值。
- 主模型为 `ypT0N0`，辅助头为 `ypT0` 和 `ypN0`。SupCon 是独立消融，使用 projection head，固定 `lambda=0.05`，只允许 `lambda=0.10` 敏感性分析。
- 主分类分支保持自然病例分布。类别感知采样只能服务 SupCon micro-batch，不能用来改变主头的训练先验。

每个 epoch 输出：
- train loss
- development 内部验证 AUC 和 AP
- 三个任务的单独损失
- 若运行 SupCon，单独记录 SupCon loss、有效正样本对数量和每类实际抽样次数
- 当前学习率
- GPU 显存和 epoch 时间

保存：
- 每个 seed 的 best checkpoint
- 每个 epoch 的 JSONL 或 CSV 日志
- 完整训练配置
- 图像-only 阶段的 `ct_embedding_preclinical` 及其版本信息
- 临床融合阶段的 `fused_embedding` 及其与 CT 向量的明确区分
- 预测表，包含 patient_id、split、y_true、probability、ypT0、ypN0、cM1、R0、treatment_start
- 不同 seed 的汇总表

模型选择规则必须预先写入配置。当前代码如果按每个 epoch 的 `time_validation` AUC 保存 `best.pt`，必须先修正后再训练。模型选择只能使用 development 内部预先固定的验证划分，或者使用预注册的固定 epoch。`time_validation` 只能在最终冻结后评估一次，不能参与 epoch 选择、早停、阈值选择、超参数搜索或任何模型修改。

训练结束后不要写论文式结论，只输出工程结果和异常情况。

普通训练与 smoke 均只使用 development 的病例与缓存。默认保留开发集训练与内部选择的既有划分。采用独立开发校准子集时，按预注册的比例显式传入 --calibration-fraction，由该子集拟合截距并选择特异性 ≥90% 的阈值。选定唯一正式模型并登记 best.pt 和 frozen.json 哈希后，由独立操作者运行 scripts/evaluate_frozen.py 一次，单独保存时间验证结果。smoke 不生成冻结发布文件。
```

## Prompt 7：训练后审计报告

```text
首轮训练结束后只做结果审计，不继续改模型。

请生成以下文件：
1. 每个 seed 的训练曲线。
2. development 与 time_validation 的 ROC-AUC、PR-AUC、Brier score、校准截距、校准斜率和可靠性图数据。
3. 预先指定的高特异性阈值，只在 development 内锁定，并在 time_validation 固定使用。报告 sensitivity、specificity、PPV、NPV、混淆矩阵和 95% bootstrap CI。
4. `ypT0N0`、`ypT0`、`ypN0` 三个任务的结果。
5. ypT0N+ 亚组，也就是 `ypT0=1` 且 `ypN0=0`，报告病例数、预测概率、误报为 ypT0N0 的数量及病例 ID。这个亚组只做错误分析，不作为重新调阈值依据。
6. 非 R0 亚组结果，并确认没有在主训练中被静默排除。
7. 按图像类型 short/int、治疗年份、原始 group、cN 分层的描述性结果。样本过少的层只展示数量和置信区间，不做过度结论。
8. 所有排除病例、缓存失败病例、NaN、重复预测和缺失标签清单。
9. 从 checkpoint 恢复后重跑验证，确认预测与原始保存结果一致。
10. 对全部 time_validation 病例计算 layer4 的 Attention 加权 Grad-CAM。分别报告 tumor core、2D 3 mm ring 和 off-target 能量占比，并执行区域遮挡验证，比较 `delta_logit_in` 与 `delta_logit_out`。
11. 列出 off-target 能量超过 50% 的病例，并从中全部抽取人工复核病例，再随机抽取 50 例作为双医生盲法复核样本。
12. 导出每折、每个 seed 的折外 `ct_embedding_preclinical`、主头概率、T/N 辅助头概率和 attention 汇总。每折检索库只能包含该折训练患者。
13. 如果运行 SupCon，报告四模式 Top-3 多数表型一致率、四模式 macro-F1、Brier 差值、校准斜率和 bootstrap 95% CI。若未达到预设门槛，标记为不进入后续检索流程。
14. 明确报告当前阶段没有 nCRT 数据、没有双治疗交互、没有治疗获益估计。

审计结论只允许使用以下措辞：
- 工程链路通过或未通过
- 在浙肿 nCIT 时间验证中的内部时间验证表现
- 需要进一步质控或重新训练的具体原因

禁止使用外部泛化、临床获益、治疗选择、因果效应、旗舰顶刊等表述。
```

## Prompt 8：冻结 CT 接口和 K=3 病理证据检索

```text
只有 Prompt 7 通过后执行本阶段。此阶段不修改 CT 编码器，不做文本对齐，不把术后病理文本输入模型推理。

请建立可追溯的折外检索库：
1. 每个 development 内部折只索引该折训练患者。验证病例不能进入自身检索库。
2. time_validation 只检索锁定的 development 训练库，不使用 time_validation 的真实标签选邻例或调参数。
3. 检索向量固定为 `ct_embedding_preclinical`，不是临床融合后的 `fused_embedding`，除非另有独立预注册分析。
4. 余弦相似度，K=3，按患者 ID 去重。
5. 既往病理报告只作为检索展示证据。推理期输入只包含治疗开始前 CT 和允许的治疗前临床变量，术后病理文本不能回写当前概率。
6. 展示脱敏后的 ypT、ypN、实际治疗臂和病理退缩证据。保留否定词、病灶部位和淋巴结分子分母，禁止自由文本摘要替换原句。
7. 预先固定 Top-3 多数模式一致率、至少一个同模式邻例比例和病理盲评指标。
8. 与单 pCR 主头、增加 T/N 辅助头和 SupCon 消融做成对比较。若 T/N 辅助头或 SupCon 未改善检索，不能把它们写入主图。
9. 生成每例检索表、相似度、邻例 ID、邻例四模式、当前病例真实四模式、是否一致和检索版本号。

严格禁止：
- 用 time_validation 结果反向选择模型、阈值或 K。
- 用术后病理文本作为推理期输入。
- 把邻例的病理结论写成当前患者结论。
- 将检索一致率解释为治疗获益或因果效应。
```

## Prompt 9：临床融合接口和本地 MDT 面板的最小验收

```text
本阶段只在图像-only CT 编码器和 K=3 检索接口冻结后执行。不要启动 nCRT 与 nCIT 双治疗交互训练，也不要实现 DPO 或大规模 RCT。

先实现第二阶段预留接口：
- `ct_embedding_preclinical`
- `fused_embedding`
- `treatment_arm`
- `endpoint`
- `time_origin`
- `validation_status`

当 nCRT 数据未完成校准时，nCRT 工具必须返回：
`validation_status=not_validated`，预测值和治疗获益字段返回空值，不得生成默认数值。

本地 Qwen3-8B 只做最后一张三面板落地图，使用相同的四个强类型 Skill 和同一病例集比较：
1. 固定脚本加模板。
2. 原版 Qwen3-8B。
3. 轻量 SFT 后的 Qwen3-8B。

四个 Skill 必须区分：
- CT 结局预测
- nCRT/nCIT 群体效应或个体获益状态
- 既往病理证据检索
- 指南与准入规则

所有数值、治疗臂、时间起点和验证状态由强类型字段渲染。测试必须覆盖：
- cM1
- ypT0N+
- 非 R0
- 日期冲突
- 治疗臂互换
- 将术后 OS 起点错误改成首剂起点
- 将邻例病理错误当成当前患者证据
- 双治疗支持域外

面板 A 报告零关键数值或语义篡改率。
面板 B 报告应拒答和应放行的 0/N 及 95% 上界。
面板 C 使用至少 3 名医生、至少 30 例边界病例进行三分类路由盲评：可比较、人工复核、硬拒答。主指标为 Fleiss’ kappa，同时报告原始一致率、Gwet AC1、二分类拒答安全指标和耗时。

本阶段不得把 κ 写成治疗共识，也不得把模板、原版或 SFT 的差异写成临床效用。
```

## 发给我审查的材料

Cursor 每个阶段完成后，把以下内容原样发回来，不要只发一句“已完成”：

1. Prompt 0 的环境报告。
2. Prompt 2 的 manifest 统计、label crosswalk 和标签冲突。
3. Prompt 2A 的治疗前临床变量字典和缺失率报告。
4. Prompt 3 的 `qc_summary.json`、short/int 分布、异常病例数和 HU 分位数摘要。
5. Prompt 4 的 5 例 smoke test 输出和可视化截图。
6. Prompt 5 的前向输出 shape、loss、梯度和 checkpoint 信息。
7. Prompt 6 的训练命令、每个 seed 的日志最后 20 行、GPU 显存和输出目录。
8. Prompt 7 的结果审计文件列表和关键指标。
9. Prompt 8 的折外检索库结构、Top-3 指标和病理盲评结果。
10. Prompt 9 的强类型结构体、not_validated 返回样例和三面板验收结果。

我会重点检查：

- 是否把 `group` 或切片随机拆分偷偷带进训练。
- 是否把 `cM1` 和非 R0 错误处理。
- 是否把 5 mm Z 轴误写成 3 mm 外扩。
- 是否存在 NRRD transpose、spacing、slice order 或 HU 偏移错误。
- 是否发生验证集调参、缓存泄漏或重复患者。
- 是否保存了可复现的模型、清单、配置和预测。
- 是否把图像-only CT 向量、CT 加临床融合向量和双治疗获益字段混为一体。
- 是否把未验证的 nCRT 结果填成数值，或把邻例病理当成当前患者结论。
- 是否能区分工程通过与医学结论。
