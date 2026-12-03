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

超过阈值、非有限loss或非有限梯度触发跳步。所有rank通过集体操作共享跳步决定，任何rank拒绝则全部拒绝。跳过时不调用Adam.step，不推进Adam step计数和动量；清空梯度。该batch仍消耗本轮数据，不自动重放；被拒绝范数不进入参考历史。连续10次跳步则报错停止，避免无有效更新地遍历数据。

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
