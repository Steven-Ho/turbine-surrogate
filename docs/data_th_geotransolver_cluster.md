# Data_TH GeoTransolver 集群实施与回传

本文件对应 [Data_TH 微调方案](data_th_geotransolver_finetuning_plan.md)。首轮集群工作测量域并行数值和显存容量。正式 ORI 对照等容量结果通过后再启动。

## 本地交付和配置

- `scripts/prepare_data_th.py` 从原始 CGNS 和工况表生成可内存映射的五场缓存、原生 1 基节点 ID、命名面边界分类、各工况网格哈希和训练集专用归一化。ORI、TLW、GE_E3 共 21 例在本地准备成功。所有同方案工况的流体坐标、单元连接和单元范围检查一致。
- `scripts/train_data_th.py` 支持检查点迁移、随机对照、按算例续训、验证、测试锁定后导出原生节点 ID，以及现有 GeoTransolver 域并行。通过 `--nodes 0` 运行完整流体域。固定采样集由几何和经核对的边界角色分层取得，各对照共享节点身份。
- 当前入口采用原生 CFX 轴向和目标训练几何坐标归一化，角色输入默认为屏蔽，输出头重新初始化。CGNS 能确认字段位置和名称，速度参考系及压力零点仍需原求解设置确认。容量通过后可以先报告目标域原生参考系下的预训练迁移试验。确认对应关系后再评估 `--coordinates source`、`--output-init affine` 和 `--roles`。
- 按旧模型语义保留入口流角、湍流强度及转速的固定输入占位。入口总压、总温和背压来自工况表。出口真实场只用于监督或评价。

## 提交首轮检查

在集群现有的 `turbine-surrogate` 工作树中从 GitHub 更新代码。批脚本默认使用 `$HOME/Dataset/Data_TH` 和项目下现有 1600 轮实验的 `velocity/GeoTransolver/best_velocity.pt`。默认阶段为四卡 `gate`，输出到 `runs/data_th_<job>`。如需更换路径，可在提交时覆盖 `DATA_TH_ROOT` 或 `DATA_TH_SOURCE`。后者也支持指向集群上的 `checkpoints.zip`。保留现有 X203 的 Python 3.10 环境，确认可导入 `torch`、`torch_geometric`、`numpy`、`scipy`、`h5py`。批脚本沿用项目的 `TURBINE_VENV`、`TURBINE_OPENGL_RUNTIME` 环境变量。

```bash
git pull --ff-only origin master
mkdir -p logs
sbatch --parsable scripts/slurm_data_th.sh
```

如果已有从本地复制的完整缓存，设置 `DATA_TH_PREPARED=/absolute/path/to/data_th_prepared_v1` 后可跳过原始 CGNS 读取。三方案完整缓存约 2.6 GiB。`gate` 和 `full` 默认只准备 ORI，缓存写入 `runs/data_th_prepared_v1_ORI`。首轮运行四卡 FP32/BF16 域并行对照与 ORI 10 万节点单卡真实两步更新。准备脚本先检查本次所需 CGNS 是否能打开。若 HDF5 报文件截断，按日志里的完整路径重新传输该文件后重试。TLW 和 GE_E3 在选择相应方案训练时才需要通过数据检查。各容量运行使用新的输出目录。作业失败后查看最后一步和日志，在新父目录重试或对已写入检查点的同配置运行使用 `--resume`。

请回传 `logs/data_th_geo_<job>.out`、`logs/data_th_geo_<job>.err`、`runs/data_th_<job>/parity_{off,bf16}/parity.json`、`runs/data_th_<job>/ori_100k/{configuration,status}.json`。若作业失败，回传现有日志及已生成的 JSON 即可。

## 整域容量与正式对照

小规模检查通过后，通过以下命令测试 ORI 原生 4,911,626 节点。脚本测两步真实更新、完整验证，并从目标检查点恢复后再更新一步。记录实际显存与 CPU 主存峰值。只有四卡容量不足时，改用新父目录并同时设置 `DATA_TH_GPUS=8` 与 `sbatch --gres=gpu:8`。

```bash
export DATA_TH_STAGE=full DATA_TH_GPUS=4
export DATA_TH_RUN_ROOT="$PWD/runs/data_th_ori_full_capacity"
sbatch --parsable scripts/slurm_data_th.sh
```

请回传整域作业日志、`ori_full/{configuration,status}.json`。完整验证耗时、峰值显存和主存用于确定正式训练的节点规模、卡数和墙钟。采样试验的结果用对应采样节点上的插值重新对照。

### ORI 单卡整域正式对照

作业 2544 在 4,911,626 节点上完成了两次冻结主干更新和整域验证，峰值预留显存 33.26 GiB。提交下列两项作业。先验证整域全参数反向的容量；该作业成功后，阵列才会运行。阵列在种子 42、43、44 下各训练一次迁移模型和两种随机初始化学习率，每个任务用一张卡，保存验证报告。阵列默认最多同时跑三项。

```bash
git pull --ff-only origin master
mkdir -p logs
probe=$(DATA_TH_STAGE=single sbatch --parsable --gres=gpu:1 scripts/slurm_data_th.sh --nodes 0 --freeze 0)
probe=${probe%%;*}
DATA_TH_STAGE=ori-array sbatch --parsable --gres=gpu:1 --dependency="afterok:$probe" --kill-on-invalid-dep=yes --array=0-8%3 scripts/slurm_data_th.sh
```

探针结果保存在 `runs/data_th_<probe>/ori_100k/status.json`（该目录名固定，`validation.nodes` 为整域节点数）。正式报告按任务写入 `runs/data_th_ori_array_<array>/`。回传探针状态、两个作业的日志以及阵列各子目录中的 `report.json`，用于验证集选优。验证报告齐全后再执行锁定测试。

正式阶段将 `DATA_TH_STAGE=fit`，默认每个作业输出到 `runs/data_th_<job>/fit`。如需自定义输出，给 A、B 的每个 seed 和学习率候选分别指定 `DATA_TH_FIT_OUTPUT`。A 使用 `--init transfer --seed SEED`，B 使用 `--init random --lr 0.0001 --seed SEED` 和 `--init random --lr 0.0003 --seed SEED`。三组共享同一个通过容量门槛的 `--nodes`。集群首次运行用 `sbatch scripts/slurm_data_th.sh` 后接上述参数。验证报告齐后，由下面命令选择 B 的学习率并判断预设门槛。

```bash
PYTHONPATH="$PWD" python scripts/compare_data_th_transfer.py \
  --transfer /path/to/a42 /path/to/a43 /path/to/a44 \
  --random /path/to/b42_lr1 /path/to/b42_lr3 /path/to/b43_lr1 /path/to/b43_lr3 /path/to/b44_lr1 /path/to/b44_lr3 \
  --output runs/data_th_validation_comparison.json
```

选定配置后对同一输出目录和参数加 `--resume --test`，从目标验证最佳检查点导出 `case007` 预测。使用指标和预测节点 ID 对齐后再做残差图。扩展固定几何试验使用 `--schemes ORI TLW GE_E3`，单独的跨几何试验增加 `--holdout-scheme X`。该方案的七档数据均从训练和选优中排除，仅在锁定测试时评估。

## ORI 内部速度误差与单工况拟合

分区诊断用 A 的原始最佳权重在 `case006` 上进行整域推理。以已命名的固壁和 FSI 面连接提取壁面顶点，计算内部节点到最近壁面顶点的距离。这是壁距代理，受表面网格分辨率影响。下游定义为轴向坐标大于 FSI 顶点的最大 X，表示整个几何下游区域；壁距分箱与下游统计可以重叠。报告包含整域和内部误差占比、节点占比与速度矢量 RMSE。

单工况拟合和分区诊断可以同时提交，各用一台独占节点、8 张卡。单工况只对 `case001` 更新，每轮一步，共 400 步，每轮也记录该工况整域训练相对 L2。验证仍为 `case006`。输入、归一化和两阶段 LR 策略沿用 A，以减少对照变量。归一化沿用原五工况训练缓存；其余四个工况不参与优化。若训练误差到第 400 轮仍在下降，先保留曲线，再决定是否追加预算。

```bash
git pull --ff-only origin master
mkdir -p logs runs
root="$PWD/runs/data_th_ori_8gpu.JCWEFqfK"
fit_root=$(mktemp -d "$PWD/runs/data_th_ori_single_case.XXXXXXXX")

DATA_TH_STAGE=ori-interior DATA_TH_GPUS=8 DATA_TH_RUN_ROOT="$root" \
  sbatch --parsable --exclusive --gres=gpu:8 --time=02:00:00 scripts/slurm_data_th.sh

DATA_TH_STAGE=fit DATA_TH_GPUS=8 DATA_TH_RUN_ROOT="$fit_root" DATA_TH_FIT_OUTPUT="$fit_root/a_case001" \
  sbatch --parsable --exclusive --gres=gpu:8 --time=08:00:00 scripts/slurm_data_th.sh \
  --nodes 0 --epochs 400 --freeze 10 --init transfer --lr 1e-3 --roles \
  --no-early-stop --equal-unfreeze-lr --seed 42 --train-case 1
```

回传 `$root/interior_<job>/case006_metrics.json`，以及 `$fit_root/a_case001/{report,status}.json`。壁距缓存保留在集群，后续不需要回传。根据分区结果，只选一个五工况 A 对照改动：

- 近壁误差占优时，传入 `--wall-features "$root/interior_<job>/wall_vertices.npz"`。新增通道取 `log1p(距最近壁面顶点的毫米值)`，原始节点类型保留，新增投影权重从零开始。
- 误差在主流或下游广泛分布时，可先传入 `--velocity-weight 2`。令三个速度通道相对静压和静温各有两倍权重，保持平均权重为一。

第三步使用不同的新输出目录，其他参数同原 8 卡 A 配置。保留原五个训练工况，去掉 `--train-case`。两个候选开关可独立运行，便于分别归因。

## ORI 背压响应四组对照

每组独占一台 8 卡节点。四组从同一 CR15 权重开始，使用 seed 42、原五工况划分、节点类型、两阶段训练和 400 轮预算，保留 `case006` 验证。每组只启用下列一项。

| 方法 | 改动 |
|---|---|
| `delta` | 在原五场 MSE 上加入成对速度差损失，以该训练对的真值差场能量归一化，权重为 1。四轮内遍历所有训练配对。 |
| `residual` | 以训练工况 `case003` 的 CFD 五场为参考，预测残差再加回参考场，保留原损失。 |
| `film` | 按训练背压中心化和缩放，在每个 GALE 块前对隐藏通道做可学习的缩放与平移。新增参数从零开始。 |
| `outlet` | 从命名 CGNS 出口面提取节点。新增出口标记和只在出口注入的归一化背压通道，保留全局工况。 |

各组 `report.json` 中的 `backpressure_response` 同时记录 `case001 - case005` 的训练内差场和 `case006 - case002` 的未见工况差场，给出速度差场相对 L2、幅值比和方向余弦。原场仍用 `case006` 速度相对 L2 选优。

## ORI 邻域选点对照

`DATA_TH_STAGE=ori-neighbors` 配合 `DATA_TH_NEIGHBOR_POLICY=nearest` 或 `stratified`。每组在独占的 8 卡节点上从同一 CR15 权重起步，使用 ORI 整域五工况和原 A 的 seed 42、400 轮设置。两组均保持半径 0.05/0.25 与邻居上限 8/32。分层方法保留一半最近邻，按固定正负轴向探针在半径的约 35%、60%、85% 处找候选，再过滤到各距离层并去重。不足的名额回填原最近邻。采用体素代表点加速探针查询，最终邻居仍引用原生网格节点；该对照没有约束拓扑连通性。原最近邻缓存可继续复用，分层缓存独立并由文件锁协调首次构建。

训练后自动读取各自的验证最优检查点，报告 `case006` 整域指标和壁距分箱。已有壁距档可通过 `DATA_TH_INTERIOR_WALL_CACHE` 传入；未提供时自动计算。重点比较 0.2 mm 内两个分箱与整域速度误差。
