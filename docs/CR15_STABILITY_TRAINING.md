# CR15：梯度异常跳步、逐模块更新裁剪、Adam beta2 对照

针对 velocity 组晚期 spike，基于同一配置从头跑五组400轮：base、点类型输入14维、regional权重 `[1,.1,.1,.1,.01]`、五场权重 `[2,2,2,1,1]`、global batch16、seed42、BF16、关闭CPU卸载。**基线不是 roles 组**，而是相同 velocity 配置、不启用新增机制的组，避免同时改变输入/损失造成混淆。

## 提交与结果

```bash
git pull
bash scripts/submit_cr15_geo_stability.sh --dry-run
bash scripts/submit_cr15_geo_stability.sh
```

| profile | 自适应梯度跳步 | 逐模块更新裁剪 | Adam betas |
|---|---|---|---|
| baseline | 关 | 关 | .9/.999 |
| grad_skip | 开 | 关 | .9/.999 |
| update_clip | 关 | .01相对上限 | .9/.999 |
| beta095 | 关 | 关 | .9/.95 |
| combined | 开 | .01相对上限 | .9/.95 |

各组独占2节点×8卡，每节点32CPU/64GiB，默认8小时，可用 `--time-limit`、`--partition`、`--account` 覆盖。全部同时运行需要10节点80卡，由Slurm实际调度。仅跑部分可用 `--profiles grad_skip combined`；不改变其他配置。默认不设置短训预算、不自动续训旧模型，prepared 和邻域缓存复用。

共同使用初始 LR=1e-3，原Plateau pat20 / rel threshold .001 / cooldown5 / factor.5 / min LR1e-6；原全局梯度范数裁剪1.0保留。**early-stop patience=401**，因此正常运行不会提前停止这次400轮实验。发生非有限更新、连续跳步上限、作业时限等仍可能中断。checkpoint和调度仍由未加权全节点 validation normalized MSE 决定；测试集只用于冻结最佳模型后的评价。

输出根目录 `runs/cr15_geo_stability_<时间>_<pid>/`，各组 `<profile>/GeoTransolver/`；父目录 `submissions.json` 保存全部作业号、配置及命令。日志 `logs/cr15_geo_stability_<profile>_<jobid>.out/.err`。带时间戳的 rank0 日志新增 `CR15 stability {...}`，包含裁剪前梯度范数、动态阈值、skip原因、累计实际更新/跳步次数、逐模块更新裁剪数量和比例。

完成后运行（标准库，不在登录节点导入Torch）：

```bash
python3 scripts/compare_cr15_geo_stability.py \
  --run-root runs/cr15_geo_stability_<实际时间和pid>
```

输出 `comparison/summary.json`、`summary.csv`、`comparison.md`。比较最佳验证MSE、测试MSE、各场物理单位RMSE及相对基线变化、向量速度RMSE、实际更新数、跳步数、训练时间。另统计验证MSE相邻两轮增大超过1.5倍的次数作为简单诊断，不能将该计数直接等同于破坏性spike。比较器要求所有组均完成400轮并核对数据identity及共有超参数。单随机种子的结果不能证明统计显著性；后续对优胜组重复种子。

## 自适应 Gradient Norm 检测与 Skip Step

每个global batch完成梯度累积和DDP同步后，取得**普通全局梯度裁剪之前**的全参数L2范数 `G`。参考窗口为最近100个已接受更新的范数，前20个已接受更新只建立参考（非有限值仍拒绝）。之后阈值：

```
threshold = max(5 * median(G_history),
                median(G_history) + 6 * 1.4826 * MAD(G_history), 1e-12)
```

超过阈值、非有限loss或非有限梯度触发跳步。所有rank通过集体操作共享跳步决定，任何rank拒绝则全部拒绝。跳过时不调用Adam.step，不推进Adam step计数和动量；清空梯度。该batch仍消耗本轮数据，不自动重放；被拒绝范数不进入参考历史。旧版本连续10次跳步报错；新提交器对 grad_skip/combined 启用下述有界回滚恢复。

参考窗口、累计更新/跳步/裁剪统计随checkpoint保存并精确恢复。日志 `step/global_step` 保持已处理global batch计数以兼容原数据游标；最终 `optimizer_steps` 是实际Adam更新数，`stability.attempted_steps` 是尝试数。train_loss统计所有有限的已处理batch（包括有限跳步batch），非有限loss不计入该均值。跳步会减少有效更新数，因此结果必须连同时间和实际更新数解释。

这些阈值是待验证的初值，并非已证明能识别所有spike。Adam预条件导致的更新异常可能没有很大的原始梯度；因此需要独立的更新裁剪组。

## 逐模块 Update Clipping

先按原Adam规则计算候选更新，再对同一模块的直接参数（例如Linear的weight和bias）联合裁剪实际参数改变量。对每个模块：

```
reference_norm = max(||theta_before||_2, .001 * sqrt(parameter_count))
scale = min(1, .01 * reference_norm / ||Adam_delta||_2)
theta_after = theta_before + scale * Adam_delta
```

即候选实际更新不超过模块参数尺度的1%，而非再次裁剪原始梯度。floor避免零初始化/极小参数的参考尺度为零。Adam一阶/二阶矩仍按原接受梯度更新，不随参数裁剪缩放；更新裁剪不是回滚优化器，也不是改成AdamW/LAMB。单独模块的纯bias参数使用同样规则；共享参数只计算一次。日志记录裁剪模块数、最小scale、裁剪前后最大相对更新。该操作增加参数快照和逐模块归约开销，实际GPU耗时需集群确认。

## 接口与兼容

训练CLI新增 `--adaptive-grad-skip`、`--grad-window`、`--grad-warmup`、`--grad-multiplier`、`--grad-mad-factor`、`--max-consecutive-skips`、`--update-clip`、`--update-param-floor` 和 `--stability-logging`。原 `--beta2` 可直接设置.95。公共Slurm脚本新增对应常用环境变量 `CR15_ADAPTIVE_GRAD_SKIP`、`CR15_UPDATE_CLIP`、`CR15_BETA2`、`CR15_STABILITY_LOGGING`、`CR15_PATIENCE`；更细阈值可作为脚本尾部CLI参数传入。

未启用新机制和新日志时不向配置添加稳定性键，原checkpoint续训保持兼容。新实验续训必须复用 `submissions.json` 的全部原配置和原输出目录，`CR15_RESUME=1`，继续用公共Slurm脚本申请同样资源；默认提交器只建立全新对照目录。不要在续训过程中切换机制，否则拒绝配置不一致。

本地CPU测试覆盖：异常阈值/参考窗口恢复、逐模块实际更新界限和Adam动量、全rank一致跳步、跳步时Adam状态不前进、单卡与2进程DDP、含跳步的精确中途续训、提交配置清理、完整报告比较和缺失结果拒绝。未在本机运行400轮真实CR15，也未提交集群作业。


## 连续异常的有界回滚恢复（新增）

新提交器为 grad_skip/combined 设置 `CR15_GRAD_RECOVERY=1`；原 baseline/update_clip/beta095 不变。CLI 为 `--grad-recovery`，仅用于 adaptive-grad-skip；参数 `--recovery-factor .5 --recovery-limit 3 --recovery-interval 10`。孤立异常仍跳步；连续10次异常触发一次恢复。

每10次接受更新保存一份CPU快照，保留最新两份；第一次拒绝后停止刷新。恢复使用较早快照，正常情况下回退约10～20次已接受更新，内容包含模型全部参数/缓冲区、Adam一二阶矩与step、已接受梯度参考窗口。全rank各持有本地快照并同步触发恢复。初始不足两份时使用已有最早快照。

恢复LR设为 `max(min_lr, .5 * min(当前LR, 锚点LR))`，不会自动恢复高LR。保留Plateau的历史验证最佳值，重置其bad-epoch计数并重新进入cooldown；不回退验证history/选优best/早停历史。恢复后重置连续拒绝计数，参考窗口恢复到锚点，异常梯度不进入窗口。不回退数据游标或RNG，不重放已经消耗的批次；已执行更新次数不扣除回滚部分，因此它不等于最终Adam状态保留的step计数。

最多3次恢复。预算用尽或LR已经无法降低时先保存last.pt再报错，避免无限重试。不承诺每次回滚都能解除异常；这是一种需要对照验证的恢复策略，不是对异常数据的判定证明。

快照与恢复事件嵌入last.pt，支持恢复发生前后精确续训，不写每步大磁盘checkpoint。日志增加 `CR15 gradient recovery`（触发step、锚点step、前后LR）；最终report新增 `gradient_recoveries`。比较器也报告恢复次数。新旧恢复策略不同，报告时应标注版本；建议从头重跑验证最终公平性。

### 续训已经失败的 grad_skip 作业

使用本次五组实验的父目录（含 submissions.json），无需在登录节点导入Torch：

```bash
git pull
python3 scripts/submit_cr15_geo_stability_resume.py \
  --run-root runs/cr15_geo_stability_<实际时间和pid>
```

默认只恢复 grad_skip。若 combined 也失败或安全停止，可显式 `--profiles grad_skip combined`；拒绝对状态仍为training或complete的目录提交，避免重复作业。日志 `logs/cr15_geo_recovery_<profile>_<jobid>.out/.err`，结果仍写原目录；保留新 resubmissions JSON。

旧checkpoint迁移必须显式启用 `--grad-recovery`；只允许新增恢复参数，其他配置仍严格核对。旧checkpoint没有快照时，使用同目录best.pt的完整模型/Adam及参考窗口作为首个锚点；保存 `recovery_migration.json` 记录原配置与新配置。数据位置和已完成轮数沿用last.pt。旧checkpoint最初加载仍然保留其当前模型，达到连续拒绝阈值后才真正执行回滚。
