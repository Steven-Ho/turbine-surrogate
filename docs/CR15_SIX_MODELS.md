# CR15 六个基线的正式训练

复用 `runs/cr15_prepared_v1`：199 train / 23 valid / 26 test / 2 baseline，只有 A 级算例；五场 u/v/w/p/T；固定六维边界条件。所有模型输入真实算例几何，禁止把求解后的性能诊断作为输入。

```bash
git pull
bash scripts/submit_cr15_models.sh --dry-run
bash scripts/submit_cr15_models.sh
```

提交六个独立容量检查及六个 afterok 正式训练作业。六组可由 Slurm 并行调度。容量检查对最大训练算例执行一次完整前向、反向和优化更新（1 卡、batch=1），不跑验证和测试；POD 在此阶段建立可复用的训练基。容量检查通过只证明最大节点算例的该次运行可行，不是所有几何峰值显存的保证。失败时对应长训不会运行，应检查日志并取消不再需要的依赖作业。

| 模型 | 单节点 GPU 数 | 规模 | 精度 | CPU/节点 | 主存/节点 | 默认时限 |
|---|---:|---|---|---:|---:|---|
| POD | 1 | base MLP / rank32 | FP32 | 8 | 64 GiB | 12h |
| UNet | 2 | small / 64³ | FP32 | 16 | 64 GiB | 12h |
| GCN | 4 | small | FP32 | 32 | 128 GiB | 24h |
| Graph_UNet | 4 | small | FP32 | 32 | 128 GiB | 24h |
| Graph_Transformer | 4 | small | FP32 | 32 | 128 GiB | 24h |
| Transolver_3 | 8 | base | BF16 | 32 | 128 GiB | 12h |

资源配置是待集群验证的起点，并非实测最优。这里按算法开销选择不同规模，属于资源适配基线，不是等参数量的架构对比。GeoTransolver 2节点16卡耗时2h23的反馈用于避免给所有基线都申请多节点，但不同算法不能据此直接推算耗时。DDP 每卡处理一个完整算例，减少卡数通过梯度累积保持全局 batch<=16，尾批为7例；增加 DDP 卡数不会分摊单个算例的显存。图模型使用下述有界执行节省单卡显存。

统一 Adam 1e-4、betas=(.9,.999)，节点加权标准化 MSE、clip1、Plateau patience20 / rel-threshold .001 / cooldown5、early stop60。目标400轮，不是强制跑满；只根据验证选最优，最终冻结 best 后输出 valid/test/baseline 的五场 RMSE、MAE、R² 和原节点预测。UNet 使用 rank-local BatchNorm，不承诺改变卡数后的数值轨迹完全相同。

```bash
# 先短训5轮，目标总轮数仍为400，之后从同一目录续训
bash scripts/submit_cr15_models.sh --epoch-budget 5 --run-root runs/cr15_baselines_short
bash scripts/submit_cr15_models.sh --resume --run-root runs/cr15_baselines_short
# 单个模型或资源覆盖
bash scripts/submit_cr15_models.sh --models GCN Graph_Transformer --gpus 8 --time-limit 24:00:00
# 只提交单模型
bash scripts/submit_cr15_models.sh --models Transolver_3
```

可通过 `--prepared`、`--partition`、`--account` 指定路径和分区。每次提交清除遗留 CR15 实验变量，防止继承 GeoTransolver 的 epoch-budget/max-updates/resume 等设置。改变规模、精度、网格或缓存路径需要与保存配置一致，不能任意改变后续训。

输出：`runs/cr15_six_models_<时间>/<模型>/`，含 configuration.json、history.json、last.pt、best.pt、report.json、predictions/{valid,test,baseline}；所有 Slurm .out/.err 在 `logs/cr15_<模型>_{capacity,train}_<jobid>.*`；时间戳日志每次优化更新打印一次，仅 rank0。共享磁盘缓存 `runs/cr15_model_cache_v1/` 可跨实验复用，缓存只由准备数据身份、训练数据及几何构造；不重新扫描原始 MAP 文件。

## 模型表示与边界

- POD：先把各训练场按最近点投影到第一个训练算例的参考网格，再以磁盘流式快照法计算均值/32模态；MLP 输入当前几何投影后256段平均坐标与6条件，输出系数；重建后按最近点返回当前算例原节点。所有目标只在训练集拟合基，valid/test 只用于评价。不同网格的映射是近似表示，会产生投影误差，不等于严格节点一一对应的 POD。
- UNet：当前几何、条件和距最近网格点距离嵌入 64³ Cartesian 网格，再回采样到全部原始节点；存在体素分辨率和插值误差，输出仍为全域五场。
- 图模型：从 MAP 的 i-fastest block_shapes / block_offsets 生成实际 HEXA_8 边；对精确重合节点加连接并保留原输出编号。没有虚构周期性、壁面或冷却孔标记；非重合块接口和周期边界未自动补连，属于当前基线限制。
- GCN / Graph_Transformer：逐 owner 节点块、包含完整层数感受野的 halo，checkpoint 前向，再拼接每个 owner 一次的全节点预测。没有独立裁块后丢弃全场目标。
- Graph_UNet：保留全局 TopK pooling，复用已有 CPU 稀疏邻接扩展及有界稀疏乘法；CPU 常量图计算不是激活卸载，仍可能成为瓶颈。
- Transolver-3：9输入通道、5输出；真实坐标+6边界作为节点特征，使用原全局切片注意力和分块/checkpoint实现。

UNet 和图模型默认 FP32；Transolver-3 默认 BF16（CPU 小样例已通过，X203 支持由容量作业实测）。UNet 的 CPU BF16 卷积检查耗时过长，因此不以它作为默认精度。

本机验证使用 CPU 合成多块/变节点数数据；没有宣称在本机完整 CR15 数据或 X203 上完成六模型容量实测。

## GeoTransolver 大学习率对照

```bash
bash scripts/submit_cr15_geo_lr2_long.sh
```

从头训练，独占2节点×8卡，base/BF16/global batch16，初始LR=2e-4，目标400轮；不设置100轮或更新次数的中途停止预算。保持原Adam betas、随机种子42、Plateau和early stop60；若触发早停，可能在400轮前结束。默认独立目录 `runs/cr15_geo_base_lr2_2nodes_400_<时间>_<PID>/GeoTransolver/`，日志 `logs/cr15_geo_lr2_long_<jobid>.out/.err`。可用 `CR15_PREPARED` 指定准备数据，用 `CR15_LR2_RUN_ROOT` 指定新实验目录；已有检查点时拒绝覆盖。默认4小时Slurm时限，可追加 `--time=08:00:00` 等调度参数。不会继承旧实验的resume、max-updates、100轮预算或其他模型名称。

## LR=2e-4 延长800轮与 LR=3e-4 从头400轮

```bash
bash scripts/submit_cr15_geo_lr_next.sh
# 有多份旧实验或使用过自定义目录时，明确指定已完成的2e-4实验：
bash scripts/submit_cr15_geo_lr_next.sh --lr2-root runs/cr15_geo_base_lr2_2nodes_400_<原时间及PID>
# 仅预览，不创建目录或提交作业：
bash scripts/submit_cr15_geo_lr_next.sh --lr2-root runs/<原2e-4目录> --dry-run
```

默认自动查找唯一一份已完成400轮、world_size16、batch16且配置匹配的 `runs/cr15_geo_base_lr2_2nodes_400_*`。提交入口仅用Python标准库，不在登录节点导入Torch。预检只读取实验元数据，不扫描原始MAP或重新登记数据；检查点张量由训练入口加载时校验。

同时提交两个无依赖作业，每个独占2节点×8卡，资源充足时并行（合计4节点32卡），否则由Slurm排队：

- `lr2_800`：复制 last.pt、best.pt 和必要元数据到新目录，从第401轮续训至总计800轮。恢复模型、Adam、Plateau、累计历史及16个rank的随机状态，不把学习率重新设置回初始值。保留原400轮结果，不复制庞大的预测文件或旧report.json。
- `lr3_400`：全新初始化，初始LR=3e-4，从头400轮，不加warmup。

两组均base/BF16、全局batch16、seed42、原betas和梯度裁剪；Plateau patience20/threshold.001/cooldown5/minLR1e-6和early stop60保持不变，因此目标轮数前仍可能早停。epoch-budget与max-updates停训预算关闭。

默认输出父目录 `runs/cr15_geo_lr_next_<时间>_<PID>/`，两组子目录分别为 `lr2_800/GeoTransolver/`、`lr3_400/GeoTransolver/`。父目录的submissions.json记录作业ID及参数，续训目录的resume_origin.json记录来源与复制文件哈希。日志在 `logs/cr15_geo_lr2_800_<jobid>.out/.err` 和 `logs/cr15_geo_lr3_400_<jobid>.out/.err`。

支持 `--output` 指定全新父目录、`--only lr2` / `--only lr3` 只提交一组、`--partition` / `--account` / `--time-limit`。默认每个作业4小时；不修改原400轮实验。后续优先基于验证曲线选择方案，测试集仅用于最终汇报。

## 初始LR=1e-3，原Plateau，800轮从头对照

```bash
bash scripts/submit_cr15_geo_lr1e3_800.sh
```

从头初始化base模型，BF16，全局batch16，独占2节点×8卡。仅初始LR提高至1e-3，目标800轮；无warmup、无余弦退火。Adam betas=(.9,.999)、梯度裁剪1.0、seed42及原Plateau（patience20、factor.5、relative threshold.001、cooldown5、minLR1e-6）保持不变，保留early stop60。非有限损失沿用训练器现有失败检查，不会静默继续。

默认时限8小时，输出独立目录 `runs/cr15_geo_base_lr1e3_2nodes_800_<时间>_<PID>/GeoTransolver/`，日志 `logs/cr15_geo_lr1e3_800_<jobid>.out/.err`。沿用 `CR15_PREPARED`，可用 `CR15_LR1E3_RUN_ROOT` 指定全新目录；拒绝覆盖已有检查点。提交入口不导入Torch，不继承短训练预算或resume设置。

## 全节点相对L2与五场误差云图（CPU）

```bash
bash scripts/submit_cr15_evaluate.sh
# 如有多份完成的1e-3实验，明确指定原训练目录：
bash scripts/submit_cr15_evaluate.sh \
  --run-root runs/cr15_geo_base_lr1e3_2nodes_800_<原时间及PID>
# 也接受直接指向 GeoTransolver 子目录；可以自定固定输出位置：
bash scripts/submit_cr15_evaluate.sh --run-root runs/<实验目录>/GeoTransolver \
  --output runs/cr15_best_evaluation
```

单节点4 CPU、16 GiB主存、2小时时限，不申请GPU，作业内强制CPU。需要完整训练目录中的 report.json、history.json（可选）和原 predictions 文件，以及 `runs/cr15_prepared_v1` 中原始准备缓存。无需 best.pt、Torch、VTK、原始MAP数据或重训练。提交时移除可能遗留的GPU资源申请环境变量。

默认只自动发现唯一的 `runs/cr15_geo_base_lr1e3_2nodes_800_*/GeoTransolver/report.json`；任何其他模型/实验可显式传 --run-root，只要是完成的CR15五场训练结果。

默认对 validation/test/baseline 全部保存算例逐例处理，精确计算：

- 五场 RMSE、MAE、R²；与原report的全节点/逐算例RMSE及全节点MAE交叉核对。
- 每算例 Relative L2 = sqrt(sum((prediction-truth)^2)/sum(truth^2))，再对算例等权平均；与Rotor37官方常用 mean-case 口径一致。
- Pooled Relative L2：先合并全部算例的平方误差、真值平方和，再开方。不要与 mean-case 混淆。
- 速度矢量相对L2：合并u/v/w三分量的平方和，保留方向误差；不是速度模长相对误差。
- 真值范数为0时相对误差记null/undefined并记录数量，不用epsilon伪造百分比；JSON的relative_l2为小数，CSV/HTML为百分数。未计算容易受零速度影响的逐点MAPE。

只有本次评价所必需的原节点ID、字段、形状、有限值和结果一致性检查；不重做原始数据审计、全量文件指纹或缓存登记。统计内存按单个算例及65536节点分块有界，不堆叠整个数据集。

默认依据全域归一化RMSE选最好/中间/最差3个测试算例，画z方向相对位置.25/.5/.75的薄层节点云图（每层最多15000点）；每个算例/层输出五场真值、预测、带符号误差，并补充抽样parity图。使用原始节点scatter，不在叶片孔洞中插值；薄层是几何范围，不是精确网格切面。真值和预测共用颜色范围，极端值可能饱和，具体约定在HTML中说明。指标始终使用全部节点，不使用绘图子集。默认45张五场三联图+9张parity图。

输出默认在训练 `GeoTransolver/cr15_evaluation_<时间>/`，并生成同名 `.zip`：

- `index.html`：指标表、训练曲线和全部云图，可离线打开。
- `field_metrics.csv`：分集合、分场全域RMSE/MAE/R²及两种相对L2百分比。
- `case_metrics.csv`：逐算例、逐场指标，便于查找各场最差算例。
- `velocity_vector_metrics.csv`：速度矢量两种相对L2百分比。
- `summary.json`、`original_report.json`：定义、所有算例指标、绘图元数据和原报告。
- `case_*_slice_*/`：五场三联图、parity图以及有限节点的紧凑NPZ；不复制完整预测或准备数据。

只下载 ZIP 即可分析，无需下载庞大训练目录。日志在 `logs/cr15_evaluate_<jobid>.out/.err`，结尾打印完整输出和ZIP路径。

可选参数：`--cases 5`、`--slice-axis x`、`--slice-fractions .2 .5 .8`、`--slice-width .01`、`--splits test --plot-split test`。若目录已迁移，使用 `--prepared /新准备目录` 定位真值缓存，预测默认从当前训练目录的predictions自动恢复；也支持重复 `--path-map OLD=NEW`。输出目录和ZIP已存在时拒绝覆盖。

## 已有预测的分区评价（不训练）

```bash
bash scripts/submit_cr15_partition_evaluate.sh
# 多份已完成实验时明确指定：
bash scripts/submit_cr15_partition_evaluate.sh --run-root runs/<原训练目录>
# 可明确结果目录并只评价测试集：
bash scripts/submit_cr15_partition_evaluate.sh --run-root runs/<原训练目录> \
 --splits test --output runs/cr15_lr1e3_partition_eval
```

单节点4 CPU、16 GiB、2小时，不申请GPU。默认自动定位唯一一份已完成的LR1e-3/800轮实验，复用report.json、完整predictions和准备缓存；仅处理报告中已有validation/test/baseline的算例，不读取训练集、不重做MAP审计、不生成训练输入、不修改真值或预测，也不实施壁面清零。

分区互斥且覆盖全部输出点：

- `cell_center`：三方向均为块内部索引；配对网格已验证此布局对应单元中心。
- `face_flag3_candidate_wall`：只有一个方向在块边界，且原网格标志存在并为3。继续称壁面候选，等待原生BC/全数据核验；不将棱角flag3混入。
- `other_flagged_face`：其他有标志的面内部点；不自行解释进出口、周期或接口。
- `unknown_face`：没有标志的面内部点，绝不使用真值速度猜测类别。
- `edge_corner_output`：两或三方向处于块边界的棱角输出，单列统计。
- `all_points`：保留全部原输出点的历史评价口径。

分类只使用块尺寸、偏移、原始点ID、原网格标志和presence mask。真值零速度仅用于诊断计数，不决定掩码；网格与预测原始点ID必须对齐。支持完整原始ID的存储行重排，分区统计必须精确加总还原全部点，并与原report的逐例/全局RMSE、MAE核对。

每区分别输出五场RMSE/MAE/R²、逐算例平均与全点合并相对L2、各场平方误差占全输出点的比例、速度矢量相对L2、速度误差模长RMS及其平方误差贡献。速度误差RMS定义为sqrt(sum(du²+dv²+dw²)/N)，不是三分量平均RMSE。零参考范数的壁面相对L2为null/undefined，改看绝对误差；空区和未定义案例数量明确记录。

默认输出 `<训练目录>/GeoTransolver/cr15_partition_evaluation_<时间>/` 和同名ZIP，包含：

- `index.html`：分区五场及速度矢量指标，误差预算图。
- `region_field_metrics.csv`：区域五场汇总。
- `region_velocity_metrics.csv`：速度误差、平方误差份额和真值零速度计数。
- `case_region_metrics.csv`：逐算例/区域/场指标。
- `error_budget.png/.pdf`：区域点数份额与速度误差份额、五场误差份额。
- `summary.json`、`original_report.json`：全部统计、定义和原始报告。

ZIP不包含原始缓存、完整预测或检查点，可直接下载分析。日志 `logs/cr15_partition_evaluate_<jobid>.out/.err` 的结尾打印完整输出路径。

目录迁移时可用 `--prepared /新准备目录`、重复 `--path-map OLD=NEW`，预测优先从当前训练目录恢复相对位置。缺少block_shapes/block_offsets/grid_integer_flags/grid_flags_present时不会从真值补造标签，应先确认准备缓存格式。

注意：内部点指标与原全点指标评价范围不同，不应把排除边界后的误差下降宣称为模型改善；误差贡献也不是重新训练收益的保证。本报告按点计权，未按单元体积/边界面积加权；保留接口副本，棱角输出不擅自认定为无效点。
