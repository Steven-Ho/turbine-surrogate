# CR15 点类型、分区损失与速度场权重对照

在已有训练集统计归一化之上，增加三组从头训练的 GeoTransolver base 对照。现有 prepared 数据和几何邻域缓存继续复用，不需要重新转换原始 MAP。新模型输入维度变化，不能直接续训旧的九通道 checkpoint。

## 集群提交

```bash
git pull
bash scripts/submit_cr15_geo_regions.sh --dry-run
bash scripts/submit_cr15_geo_regions.sh
```

默认三组独立提交，每组独占 2 节点 × 8 GPU；若同时运行，共需 6 节点、48 GPU。可只提交其中一组：

```bash
bash scripts/submit_cr15_geo_regions.sh --profiles velocity
```

每组目标 800 轮，global batch=16、seed=42、BF16、关闭 CPU 卸载，Adam 初始 LR=1e-3、betas=(.9,.999)、clip=1，仍使用 Plateau（patience20、relative threshold .001、cooldown5、factor .5、min LR 1e-6），early stop60。默认时限8h，可用 `--time-limit 12:00:00` 覆盖。目标轮数不保证跑满，时限中断后保留已有安全 checkpoint。

| profile | 点类型输入 | 损失 | u/v/w/p/T 权重 |
|---|---|---|---|
| roles | 五类 one-hot | 原来的全节点 MSE | 1/1/1/1/1 |
| regional | 五类 one-hot | 分区均值加权 | 1/1/1/1/1 |
| velocity | 五类 one-hot | 分区均值加权 | 2/2/2/1/1 |

`roles` 与原实验比较点类型的作用；`regional` 与 `roles` 比较分区损失；`velocity` 与 `regional` 比较速度权重。所有组保留相同的数据划分和未经加权的验证 normalized MSE，用于 best、Plateau 和 early stop。测试集不参与选权重。

## 输入身份与缓存

输入按顺序为 `[x,y,z,五类one-hot,六维工况]`，共14维。工况仍是最后6维，输出仍为全网格五个物理场。

五类分别为：体单元中心、flag3 的面内候选壁面、其他已标记面内点、未标记面内点、棱边/角点输出。分类只用 block_shapes/block_offsets、原节点 ID、原始网格标记及其有效位，不读取速度真值或其他求解后诊断列。flag3 身份仅在已核验的 CR15 规则范围内使用；棱边/角点单独分类，不能把所有 flag3 点都强制设零。

首次按需生成每个算例的点类型磁盘缓存，默认在 `runs/cr15_point_role_cache_v1/<prepared identity>/`；跨 rank 使用文件锁和原子写入，后续复用。可用 `CR15_POINT_ROLE_CACHE_DIR` 配置（默认提交器固定为上述项目目录）。不做原始数据全量复核；数据改变后应重新 prepare 并获得新的 identity。

## 损失定义

所有场先使用训练集统计进行标准化。记 `S[r,c]` 为当前全局 batch 的分区 r、通道 c 的误差平方和，`N[r]` 为该区节点数。

- node：`L = sum_c a[c] * sum_r S[r,c] / sum_r N[r]`。
- regional：`L = sum_r b[r] * sum_c a[c] * S[r,c] / N[r]`。

`a` 为归一化通道权重；`b` 为当前 batch 非空区域内归一化的区域权重。区域权重初值依次为 `[1, .1, .1, .1, .01]`，属于需要验证的实验设置，并非已证实最优。它防止节点较少区域被纯节点数量淹没，同时避免按区域完全等权过度强调边缘点。没有丢弃壁面/棱角节点，也没有硬置零。

速度加权时，三个速度通道合计占通道权重75%（原来60%）；仍需检查压力和温度是否退化。DDP 先求全局区域节点数，再归一化梯度；尾批和单卡梯度累积遵循同一目标，而非各 rank 的局部区域均值直接平均。

## 日志、结果与续训

日志：`logs/cr15_geo_regions_<profile>_<jobid>.out/.err`，延续每 batch 带时间戳的 rank0 日志，并增加 weighted_loss、五区节点数；每 epoch 增加分区验证 normalized MSE。原 `train/val/loss` 仍是五场等权的全节点 normalized MSE，可与旧实验直接比较。

结果：`runs/cr15_geo_region_controls_<时间>_<pid>/<profile>/GeoTransolver/`；父目录 `submissions.json` 保存作业号和完整环境配置。`history.json` 新增 train_objective、validation_objective；最终 `report.json` 在 valid/test/baseline 指标下新增各区节点数、五场 normalized MSE 和加权目标，原五场物理单位 RMSE/MAE/R² 与预测输出保留。epoch 训练目标由整轮累计 SSE/节点数重算，不等于逐 batch 加权损失的简单平均。

如需先短训，可加 `--epoch-budget 5`。提交器总是建立新实验；续训已有新模型请复用 `submissions.json` 中该 profile 的所有 CR15 环境设置，仅改 `CR15_RESUME=1`、`CR15_EPOCH_BUDGET=0`、原 `CR15_RUN_ROOT`，再提交 `scripts/slurm_cr15_train.sh`（同样申请独占2节点×8卡）。不要用提交器重新建目录冒充续训。

旧训练命令不启用新选项时，维持原九维输入、节点损失及旧 checkpoint 配置兼容性。新增点类型当前限 GeoTransolver；损失权重参数可供共享训练器使用。本次本地只进行 CPU 数值、DDP、续训与提交脚本测试；真实 CR15 GPU 耗时和精度需在集群验证。
