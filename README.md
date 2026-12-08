# turbine-surrogate

从 `/data/hesc/qiyuan-dist` 提取的 Rotor37 代理模型项目，预测工况 `Omega、P` 对应的节点 `Pressure` 场。对应源码为 `tfai/models/gcn.py`；当前 GCN 实际采用 MeshGraphNet 消息传递结构。

## 数据与代码

- `data/rotor37/`：1000 个原始 VTU 文件及原目录附件，全部为独立副本。
- `exp_rotor37_GCN/data/raw/`：上游样本表。
- `exp_rotor37_GCN/model_rotor37_GCN/`：上游权重及训练记录，仅保留作参考；本项目运行使用新训练的权重。
- `tfai/`、`scripts/`：完整代理模型、数据处理、训练及评估源码。
- `SOURCE_MANIFEST.json`：初次复制时逐文件验证的源文件 SHA-256 清单；后续配置调整不会重写该来源记录。
- `README.upstream.md`、`configs/*_upstream.yaml`：上游说明与原始训练、评估模板。

Rotor37 通常称为压气机转子算例；当前源目录只确认找到这套转子数据，未据此将其改称涡轮数据。
数据、模型、虚拟环境及 `runs/` 运行产物保存在磁盘，已被 Git 忽略。没有复制上游的预处理缓存和旧评估输出。

## 环境

当前独立环境为 `.venv`：Python 3.11、PyTorch 2.5.1+cu124、PyTorch Geometric 2.6.1、VTK 9.2.6、NumPy 1.26.4。
CUDA PyTorch 及其运行依赖从本机已有环境复制为独立文件，没有连接到其他项目 site-packages；来源见 `verification/local_torch_bootstrap.json`。其他依赖经 pip 安装，源码以 editable 方式安装。
`requirements-linux-cu124.lock` 保存实际依赖版本；`uv.lock` 是上游原始文件，本项目使用 pip 工作流。

在项目目录执行以下命令（需要沙箱外 GPU 访问权限；当前机器为 RTX 3090）：

```bash
cd /data/hesc/Projects/turbine-surrogate
source .venv/bin/activate
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

在其他机器重新建立 CUDA 12.4 环境：

```bash
PYTHON=/path/to/python3.11 bash scripts/setup_cuda.sh
```

也提供 `scripts/setup_cpu.sh`；可通过 `general.device=cpu` 显式选择 CPU。若下载较慢，可为普通 PyPI 依赖设置 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple`。

## 划分与运行

```bash
python scripts/prepare_rotor37.py
```

固定 seed=42，先留出 100 个独立测试样本，另外 900 个由训练入口分为 800 个训练样本和 100 个验证样本。所有归一化参数由训练集计算。上游原 `test.csv` 的 3 个样本与 `samples.csv` 重叠，因此不使用该表作为本项目独立测试集。

完整训练（默认 100 epochs，完整网格、不分块，自动选择 GPU）：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg python scripts/train.py
```

一个 epoch 的全量流程验证，以及独立测试：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg python scripts/train.py training.epochs=1
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg python scripts/evaluate.py
python scripts/verify_smoke.py --full
```

快速流程验证使用 6 个训练、2 个验证、2 个独立测试样本，保持完整的 29773 节点网格和 GCN small 结构：

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg python scripts/train.py --config-name train_smoke
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg python scripts/evaluate.py --config-name evaluate_smoke
python scripts/verify_smoke.py
```

快速验证只更新 2 个 optimizer steps，用于验证可运行性，不代表预测精度。全量一个 epoch 也只是流程验证，模型精度需继续训练评估。
运行 `prepare_rotor37.py` 会重建原始样本表，使用固定种子保持划分不变；运行训练默认从头训练并覆盖该实验模型，使用不同的 `general.experiment` 并同时指定 `general.train_samples=runs/rotor37/data/raw/samples.csv` 可保存新实验。

## 输出

完整实验在 `runs/rotor37/`，快速实验在 `runs/rotor37_smoke/`：

- `train/best_model.pt`：最佳验证模型，独立评估结果也写入此文件。
- `train/last_checkpoint.pt`：完整续训检查点。
- `train/train.log`：预处理、优化器步数、训练和验证损失。
- `evaluate/test/`：独立测试指标、散点表和图。
- 测试预测 VTU 文件由上游评估链路生成，具体路径可查 `evaluate/test/evaluate.log`。
- `verification/smoke_report.json`、`verification/full_report.json`：划分互斥性、训练步数、有限权重和实际测试指标的核验结果。

训练和测试入口均使用本项目路径，不依赖 `/data/hesc/qiyuan-dist` 中的运行数据。

## 本项目修复

全量训练的训练目标超过 2^24 个值，上游 `torch.quantile` 在计算 MAPE 的 p95 尺度时会报错。`tfai/data/data_pipeline.py` 对大数组改用 NumPy 精确线性分位数计算，不抽样；小数组保留原行为。回归测试覆盖大数组和非有限值过滤：

```bash
OMP_NUM_THREADS=4 python -m unittest discover -s tests -v
```

## 已完成的验证（2026-11-06）

- 独立 CUDA 环境可用，`pip check` 无缺失依赖；GPU 运行证据见 `verification/environment.json`。
- 大数组分位数计算的两项回归测试通过。
- 完整数据覆盖：800 训练、100 验证、100 独立测试，三组互斥；全部样本路径有效。
- GCN small 实际完成一个 epoch、800 个优化器步骤，训练损失 0.012330，验证损失 0.013686。
- 100 个测试样本的预测和目标 VTU 全部写出，无失败。
- 一轮训练后独立测试：MAPE 18.162%，R² 0.239962，RMSE 30705.939。这是可运行性验证结果，尚未完成精度调优。
- 可审阅结果见 `verification/full_report.json`、`verification/smoke_report.json`、`verification/asset_audit.json`。

## 五模型多轮训练对比

统一实验协议、运行和评分方式见 [BENCHMARK.md](BENCHMARK.md)。
正式实验使用 POD、UNet、GCN、Graph_UNet、Graph_Transformer，同一 800/100/100 划分、20 epochs，并在原始 VTU 节点上统一评分。

```bash
python scripts/benchmark_status.py
python scripts/compare_models.py --epochs 20
```

最终报告输出至 `reports/comparison20/REPORT.md`。训练中请先查看状态，避免重复运行调度脚本覆盖任务。

## 五模型 20 轮实测结果（2026-11-06）

所有模型已实际完成 20 轮训练、16000 个优化器步骤，并对同一 100 个独立测试工况完成测试。下表在每个样本自己的原始网格节点上统一评分；完整图表与协议见 [对比报告](reports/comparison20/REPORT.md)。

| 模型 | MAPE (%) | RMSE (Pa) | R² |
|---|---:|---:|---:|
| POD | 2.876 | 3980.6 | 0.9872 |
| GCN | 12.511 | 20111.0 | 0.6740 |
| Graph_Transformer | 16.414 | 23201.8 | 0.5661 |
| Graph_UNet | 16.571 | 23373.7 | 0.5596 |
| UNet | 20.201 | 26040.9 | 0.4534 |

训练集平均场基线 MAPE 为 3.957%，本轮仅 POD 优于该基线。此为单种子、相同样本遍历预算的首轮比较，尚未做逐模型调参；数据存在坐标变化，本轮采用相同节点拓扑上的参考几何训练设定，不代表任意几何泛化能力。

POD 验证集泄漏、U-Net 曲面采样/反归一化/背景输入、逐样本几何写回及逆插值缓存问题均已修复，14 项回归测试通过。有效 U-Net 实验位于 `runs/comparison20_surface/UNet`，旧无效运行明确排除。

## 静子叶片全流场样例

已从 `/data/hesc/测试数据/case4` 提取网格与边界条件到节点 `u,v,w,p,T` 的单工况样例（5503387 节点、16074294 体单元）。输入/标签分离、原始网格对齐和多输出图模型接口已验证；尚无跨工况泛化模型。见 [样例报告与建模方案](reports/stator_case/REPORT.md)。

## Transolver-3 / GeoTransolver

新增两个官方模型的 Rotor37 适配、环境版本和复现命令见 [docs/transolver_rotor37.md](docs/transolver_rotor37.md)。扩展后的实际依赖锁文件为 `requirements-transolver.lock.txt`；原 `requirements-linux-cu124.lock` 对应此前五模型环境。

训练入口分别使用 `--config-name train_rotor37_transolver_3` 和 `--config-name train_rotor37_geotransolver`。统一训练及测试由 `scripts/run_benchmark.py --phase train --epochs 20 --models Transolver_3 GeoTransolver --run-root runs/transolver_comparison20` 执行；完成后运行 `scripts/compare_transolvers.py`，生成 [七模型比较报告](reports/transolver_comparison20/REPORT.md)。

长训练、自动降学习率、200→400 轮延长策略及 POD 对照见 [长训练方案](docs/transolver_long_training.md)，入口为 `scripts/run_long_training.py`。

## faNN 正式训练

faNN 的 epoch 训练、验证选优、调度早停、完整续训、独立测试及 Slurm 提交见 [正式训练说明](docs/fann_formal_training.md)。一键入口为 `bash scripts/submit_fann_formal.sh`。默认 full 数据模式使用全部节点；神经模型支持多节点数据并行，GeoTransolver另提供实验性网格域并行（见正式训练说明中的4卡检查及8节点入口），X203域并行显存与性能仍需集群实测。旧 `run_fann.py --smoke` 保留为局部接口调试入口。


## CR15 MAP数据准备（第1–3步）

入口`scripts/prepare_cr15_map.py`使用已完成的`scripts/audit_cr15_map.py`报告，生成独立于faNN的CR15五场缓存；此处尚不接入训练，也不改动既定FANN_SPLITS。CPU依赖仅NumPy和标准库，不导入Torch/VTK，不需要GPU。

集群运行时，`--root`沿用审计时的数据根目录，`--audit`为该次审计的输出目录（包含summary.json、eligible_A.csv）。使用新输出目录：

```bash
git pull
bash scripts/submit_cr15_prepare.sh \
  --root /实际路径/CR15_stator_400_MAP_results \
  --audit /实际路径/已通过的审计报告目录 \
  --output runs/cr15_prepared_v1 --workers 2
```

提交单节点CPU任务，4CPU、32G主存、6小时上限，日志logs/cr15_prepare_<job>.out/.err。若不经Slurm，可在有NumPy的CPU环境中直接运行同参数的`python scripts/prepare_cr15_map.py ...`。无需重新运行全库审计：读取原审计的source SHA256作为身份记录，不重复计算源文件哈希；转换过程仍检查当前读取的记录长度、形状、有限值、正压力/温度及通道声明，避免生成错位或损坏缓存。

首轮仅A级，保持原train/validation/test/baseline划分。本机同版清单402例包含A级250例：train199、valid23、test26、baseline2；B级152例单独列入excluded_B.csv，不转换、不混入真值训练。基准2例单独转换但不进入训练/归一化。最终数量始终以集群实际清单和原审计一致性为准，不凭文件名或训练目录重新随机划分。

输出包括：

- eligible_A.csv / excluded_B.csv：仅身份、原划分及设计/网格质量元数据。
- diagnostics_only.csv：原清单全部列，仅供诊断；其中已求解流量、压比、实际出口压力/温度不得作为输入。
- samples/<sample>.npz：原始物理坐标float32、五场targets、输出名/单位、固定边界向量、块形状/偏移/节点编号、原始整数标记及其存在掩码。无Density、无伪造wall_distance、无把整数标记自动解释为边界/有效节点掩码。
- metadata/<sample>.json：审计源身份、精度转换误差、块布局、目标统计及必要提示。
- splits.json：相对缓存根目录的train/valid/test/baseline列表；不改变原validation成员。
- train_statistics.json：仅训练集坐标界限和五场均值/标准差，缓存本身保留物理量，不提前标准化。
- contract.json / plan.json / summary.json：字段、边界、来源与完成状态。全A级完成时cache_ready=true；不代表已实现下一步CR15训练适配。

通道映射来自`configs/datasets/cr15_map_v1.json`：MAP八通道中取[1,2,3,0,4]得到u/v/w/静压/静温，不将湍流黏度、转捩量或比热比当密度。完整坐标必须来自审计确认的ofmeshplt.xyz，明确拒绝inmeshcfd.xyz。按原块序拼接，各块i最快、再j再k；节点ID为这一拼接顺序的零基编号，可结合块偏移/维数还原(i,j,k)。接口重复坐标和原始整数标记原样保留，不自行过滤或推断接口连接。MAP输出坐标按米记录，不套用CAD毫米缩放。

固定边界向量为进口总压2500000Pa、进口总温1850K、进口气流角0度、湍流强度0.014、出口参考静压1314400Pa、转速0rpm；来源为交付README的统一求解设置，不能用清单里的实际ps_out_pa代替参考边界。叶片数42作为固定元数据。此数据主要检验几何变化，不能据此声称覆盖可变边界条件。本机无逐例原生边界输入文件，因此来源标记为数据集声明，不伪称已逐例解析验证。标签标记quasi_steady_not_convergence_certified。

中断后复用已生成缓存：

```bash
bash scripts/submit_cr15_prepare.sh \
  --root /实际路径/CR15_stator_400_MAP_results \
  --audit /实际路径/已通过的审计报告目录 \
  --output runs/cr15_prepared_v1 --workers 2 --resume
```

续跑对相同contract/审计源身份/split的完整单例直接复用，不重读原始网格/场；不完整单例重新转换。输出被标记failed/partial时不能作为完整训练缓存。可用`--samples CR15S_0001 CR15W_0001`在独立目录先做小样例，随后去掉--samples并--resume补齐A级；或用`--plan-only`只生成选择计划（不强制审计路径，不产出网格/场缓存）。路径迁移支持重复`--path-map OLD=NEW`，完整审计与manifest仍须对应同一数据集。

本机真实402行清单的选择计划已生成于runs/cr15_preparation_plan_20261127；CR15S_0001、CR15W_0001的真实八场解析与独立审计逐块范围一致。本机缺ofmeshplt.xyz，未声称完成真实网格/末场配对转换；合成测试覆盖多块大小端格式、映射、输入网格拒绝、审计split一致性、原始标记保留、无求解量输入、train-only统计和缓存续跑。本机代表旧可视化metadata哈希不同于当前末场，故图/统计不作为标签来源，转换记录此类提示但以原审计指定末场为准。


## CR15 GeoTransolver五场训练适配

读取已完成的`runs/cr15_prepared_v1`，固定199/23/26/2原划分，不接触原MAP文件、不重复原数据登记或哈希核查。独立入口`scripts/train_cr15.py`与`tfai.benchmarks.cr15`使用train_statistics.json的训练集统计；输入为归一化坐标加6项声明边界条件，输出u/v/w/静压/静温五场。无密度推导、无求解监视量输入、无伪造壁距/近壁指标。保持原块节点及接口重复点，不解释尚未确认语义的整数标记。原faNN六场入口和FANN_SPLITS不变。

先在集群依次运行容量检查和5轮短训，支持一键带依赖提交：

```bash
git pull
bash scripts/submit_cr15_check_and_short.sh
```

该命令提交两个单卡任务，短训带`afterok`依赖，容量检查失败时不会启动。也可以分别提交：

```bash
bash scripts/submit_cr15_capacity.sh
# 查看容量任务成功结束及峰值显存后：
bash scripts/submit_cr15_short.sh
```

默认CR15_PREPARED为项目下runs/cr15_prepared_v1；可提前export CR15_PREPARED为其他完整缓存目录。两个任务都用base、BF16、32768节点分块、关闭CPU卸载，申请1GPU、8CPU、32G主存。容量任务按节点数降序取两个最大训练算例做真实前反向/Adam更新，每次一例，计划保存退出；不读取验证/测试/基准标签，也不把这两步的权重传给短训。结果runs/cr15_geo_base_capacity_<时间>/GeoTransolver/status.json中有逐rank峰值显存和CPU主存；日志logs/cr15_capacity_<job>.out/.err。

短训从seed42新模型开始，单卡梯度累积16个完整算例后更新，有效batch最多16。199例每轮13次更新（12×16+7），5轮65次更新；只验证、不进行最终测试选择/导出。结果runs/cr15_geo_base_short_<时间>/GeoTransolver，日志logs/cr15_short_<job>.out/.err。每次更新打印时间戳、loss、lr、rank0_seconds和峰值显存，每轮保存last.pt，最优验证保存best.pt。到达epoch_budget计划停止并正常退出0。可通过CR15_CAPACITY_ROOT和CR15_SHORT_ROOT分别指定新的独立目录。

CR15独立默认超参数：Adam lr1e-4、betas=(0.9,0.999)、grad_clip1；ReduceLROnPlateau patience20、relative threshold0.001、cooldown5、factor0.5、min_lr1e-6；早停60。相比原faNN采取更缓慢的调度，不修改现有faNN运行。总目标400轮，epoch_budget5只限制当前启动轮数。

短训验证后，可在匹配配置下续训至总400轮（此命令才会启动长训）：

```bash
export CR15_RUN_ROOT=runs/cr15_geo_base_short_<原时间>
export CR15_PREPARED="$PWD/runs/cr15_prepared_v1"
export CR15_RESUME=1 CR15_EPOCH_BUDGET=0 CR15_BATCH_CASES=16
unset CR15_MAX_UPDATES
sbatch --time=1-00:00:00 --export=ALL scripts/slurm_cr15_train.sh
```

保持base/BF16/原优化器与调度超参数；不要将单卡capacity目录或faNN检查点误作正式续训。墙钟保护仍为提前15分钟USR1，完成全局batch后安全保存，保留已完成的epoch与未完成epoch的位置和累计loss。原400轮目标可以在CLI中指定；中断续训不重置优化器/调度器/RNG。相同拓扑CPU已验证权重和历史精确一致。改变GPU数时仍保留有效batch，但不承诺浮点训练轨迹相同。

可选单/多节点DDP入口仍是slurm_cr15_train.sh：例如8卡节点设CR15_GPUS_PER_NODE=8并用sbatch --nodes=1 --gres=gpu:8；两节点各8卡则--nodes=2 --gres=gpu:8。CR15_BATCH_CASES仍为16，相应减少累积次数，GPU数不能大于global batch；真实尾批允许空闲rank零梯度参与。梯度按每批所有实际节点元素归一化，不平均逐算例RMSE，不复制/丢弃训练算例。此阶段未启用CR15域并行，先用较小的CR15网格验证单卡容量。

正常完成总训练或早停后，冻结best.pt，依次评估验证集、测试集和独立baseline，输出report.json中的五场RMSE/MAE/R²及原节点编号对齐的物理单位预测NPZ；标签仍标quasi_steady_not_convergence_certified。现有CPU可视化入口支持五场与六场：

```bash
bash scripts/submit_fann_visualize.sh --run-root "$CR15_RUN_ROOT"
```

仅在有complete report.json时运行。近壁指标在CR15中明确缺省，因为未提供经过确认的壁距/壁面标签。CPU回归覆盖单卡累积与DDP梯度一致、变节点数和尾批、完整五场指标、最大训练例容量探测不读测试标签、精确续训、五场预测可视化，以及原faNN六场/域并行兼容。X203真实显存/耗时需运行上述单卡检查确认。


### CR15两节点16卡：1个完整epoch计时

```bash
git pull
bash scripts/submit_cr15_2nodes_one_epoch.sh
```

独占2节点，每节点8卡、32CPU、64G主存，申请2小时。GeoTransolver base、BF16、关闭CPU卸载、lr1e-4，有效batch最多16，每卡每次1个完整算例；不进行网格域分片。新开seed42实验，不续用单卡短训的权重。原199训练例每轮13次更新（12×16+7），尾批9个空闲rank仍参与必要零梯度同步。完整训练和23例验证后按epoch_budget=1安全保存退出0，不跑最终测试导出，总目标仍保留400供后续续训。

默认缓存runs/cr15_prepared_v1，输出runs/cr15_geo_base_2nodes_1epoch_<时间>/GeoTransolver；可用CR15_TWO_NODE_ROOT指定新的独立目录。日志logs/cr15_2n1ep_<job>.out/.err。检查启动world_size=16、global_batch<=16，结尾epoch=1/400 step=13和stop_reason=epoch_budget；将含验证/保存的完整墙钟与单卡对比，首次邻域缓存生成的时间应单独考虑。CPU模拟提交验证资源、原超参数、独立输出及残留变量覆盖，实际双节点运行由集群执行上述命令完成。


### CR15两节点16卡：从1轮短训续训至总400轮

两节点1轮任务成功保存后：

```bash
git pull
bash scripts/submit_cr15_2nodes_long.sh
```

自动定位唯一已安全停止的runs/cr15_geo_base_2nodes_1epoch_*实验，按status/history/configuration JSON核对CR15、16rank、batch16、base/BF16和原配置，不在登录节点导入Torch，也不重新扫描原MAP数据。多个候选时明确指定：

```bash
bash scripts/submit_cr15_2nodes_long.sh --run-root runs/cr15_geo_base_2nodes_1epoch_<原时间>
```

恢复原last.pt中的模型、Adam、调度器、RNG及未完成epoch位置；已完成1轮则剩余最多399轮，总训练目标400轮（最多5200次更新），原早停60保留。禁用epoch_budget/max_updates短训限制，结束后冻结最佳验证检查点并执行五场验证/测试/独立baseline评估及预测导出。结果仍在原目录，日志logs/cr15_2n_long_<job>.out/.err。

独占2节点×8卡，每节点32CPU、64G主存，默认24小时墙钟（CR15_TIME_LIMIT或命令尾--time可覆盖），提前15分钟USR1安全保存。超时安全中断后可对同一目录重复提交续训；如果400轮已训练完而最终评估中断，入口也允许恢复后仅完成评估。原slurm_cr15_train.sh在计算节点继续做完整checkpoint/cache一致性检查。CPU模拟提交已覆盖拓扑、原配置、预算清除和拒绝误用单卡实验，真正的集群提交由上述命令发起。

### CR15 点类型与分区损失对照

`bash scripts/submit_cr15_geo_regions.sh` 提交三组从头训练：点类型输入、分区损失、速度场加权。每组独占2节点16卡，保留原验证指标用于选优；复用 prepared 和几何缓存。配置、日志、缓存及续训说明见 [CR15_REGION_TRAINING.md](docs/CR15_REGION_TRAINING.md)。

### CR15 稳定训练五组对照

`bash scripts/submit_cr15_geo_stability.sh` 从头提交 baseline、梯度异常跳步、逐模块Adam更新裁剪、beta2=.95、三机制叠加五组400轮训练。各组独占2节点16卡，共用 velocity 输入/损失与原LR调度；日志及统计包含跳步和实际参数更新。训练后用 `scripts/compare_cr15_geo_stability.py` 汇总与基线的误差和耗时对比。详见 [CR15_STABILITY_TRAINING.md](docs/CR15_STABILITY_TRAINING.md)。

### CR15 beta2=.95 的四组800轮对照

`bash scripts/submit_cr15_geo_beta095_compare800.sh` 从头并行提交原9维baseline、roles、regional、velocity；统一Adam beta2=.95、800轮、关闭提前早停及额外稳定机制，每组独占2节点16卡。运行说明和汇总命令见 [CR15_BETA095_COMPARE800.md](docs/CR15_BETA095_COMPARE800.md)。

### CR15 三组继续至1600轮并跟踪速度误差

`bash scripts/submit_cr15_geo_beta095_continue.sh` 自动定位唯一800轮实验，将roles/regional/velocity复制到独立目录续训至1600轮，保留原LR/Adam/Plateau，并分别输出五场MSE最优与速度向量相对L2最优模型。见 [CR15_CONTINUE1600.md](docs/CR15_CONTINUE1600.md)。

### CR15 综合分析报告

训练对照、续训、L2/VRMSE、分区与近壁误差、原始数据核验、条带与S1可视化修正、面积加权评价，统一整理于 [CR15_ANALYSIS_REPORT.md](docs/CR15_ANALYSIS_REPORT.md)。
