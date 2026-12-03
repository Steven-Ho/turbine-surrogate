# CR15 四组输入/损失对照：beta2=.95、800轮

```bash
git pull
bash scripts/submit_cr15_geo_beta095_compare800.sh --dry-run
bash scripts/submit_cr15_geo_beta095_compare800.sh
```

| profile | 模型输入 | 损失 |
|---|---|---|
| baseline | 原9维：xyz＋6工况，无点类型 | 全节点、五场等权 |
| roles | 14维：xyz＋5类点类型＋6工况 | 全节点、五场等权 |
| regional | 同roles | 分区权重1/.1/.1/.1/.01，五场等权 |
| velocity | 同roles | 同regional，u/v/w/p/T权重2/2/2/1/1 |

这里 baseline 指未加点类型的原始 CR15 GeoTransolver base 输入/损失，**不是上一轮稳定性实验中的 velocity baseline**。四组都使用当前CR15适配代码与训练集归一化，不代表逐行复现官方论文训练协议。分区身份不使用求解后真值。

共同配置：从头训练800轮、GeoTransolver base、Adam betas=(.9,.95)、初始LR=1e-3、原Plateau patience20/threshold .001/cooldown5/factor.5/minLR1e-6；全局梯度裁剪1.0保留，BF16、seed42、global batch16、关闭CPU卸载。early-stop patience801，正常训练不会因早停提前结束。异常梯度Skip Step、回滚恢复、逐层Update Clipping全部关闭；仅保留相同的梯度范数诊断日志，以隔离本轮输入/损失差异。

每组独占2节点×8卡，四个独立作业无依赖，可同时运行；同时运行需8节点64卡，启动时间以Slurm调度为准。每节点32CPU、64GiB主存，默认时限8小时，可用 `--time-limit`、`--partition`、`--account` 配置。复用 `runs/cr15_prepared_v1` 与邻域/点类型缓存；baseline不需要点类型缓存。不重新prepare或扫描原始MAP数据。

输出根目录 `runs/cr15_geo_beta095_800_<时间>_<pid>/`；各组结果在 `<profile>/GeoTransolver/`。`submissions.json`保存四组作业号、命令和环境设置；所有日志在 `logs/cr15_geo_beta095_800_<profile>_<jobid>.out/.err`。拒绝覆盖已有实验。可用 `--profiles baseline roles` 只提交部分组，但完整比较需要四组都完成。

800轮全部完成后，在项目根目录运行标准库比较程序：

```bash
python3 scripts/compare_cr15_geo_beta095.py \
  --run-root runs/cr15_geo_beta095_800_<实际时间和pid>
```

输出 `comparison/summary.json`、`summary.csv`、`comparison.md`。统计最佳验证MSE、冻结最佳checkpoint的测试MSE、五场RMSE及相对baseline变化、速度向量RMSE、训练时间和验证误差突增次数；检查共同配置、数据identity、800轮完整性及四个profile定义。最佳checkpoint、Plateau均依据原未加权验证MSE；测试集不参与选优。单种子结果只能作为初步对照。

时限中断后续训应复用 `submissions.json` 的该组完整环境及原目录，仅设置 `CR15_RESUME=1`、`CR15_EPOCH_BUDGET=0`，再以原独占2节点资源提交 `scripts/slurm_cr15_train.sh`。本提交器只创建新实验，不自动恢复旧实验；上一轮grad_skip恢复脚本不适用于本组。已有 checkpoint 不能跨9维/14维输入复用。

本次只修改提交/汇总脚本，未改变训练器；测试以模拟sbatch验证四组资源、参数和残留环境清理，并验证汇总校验。实际800轮由集群提交执行。
