# CR15 roles/regional/velocity：800轮续训至总1600轮

```bash
git pull
bash scripts/submit_cr15_geo_beta095_continue.sh
```

自动查找唯一的 `runs/cr15_geo_beta095_800_*` 实验。多个候选时指定源父目录：

```bash
bash scripts/submit_cr15_geo_beta095_continue.sh \
  --run-root runs/cr15_geo_beta095_800_<实际时间和pid>
```

默认 roles、regional、velocity 三个独立续训作业；baseline不续训。各组继承原独占2节点16卡及Slurm资源，可同时运行，共6节点48卡，默认仍8小时。可加 `--dry-run` 检查、`--profiles` 选择部分组。

复制每组last.pt/best.pt/history/configuration及800轮报告，创建独立的 `runs/cr15_geo_beta095_1600_<时间>_<pid>/<profile>/GeoTransolver/`，原800轮目录及预测不改动。新父目录submissions.json保留来源、环境、命令和新作业号。旧报告另存report_800.json。日志统一在 `logs/cr15_geo_beta095_1600_<profile>_<jobid>.out/.err`。

从last.pt恢复模型、Adam完整状态、Plateau、RNG、训练游标和梯度诊断历史，目标总1600轮（再训练800轮），early-stop patience增至1601。beta2=.95、损失、输入、batch、seed不变；不重置LR。按当前已收到结果，roles和velocity从1.25e-4、regional从1.5625e-5继续，实际以checkpoint为准。训练器仅允许增加轮数时提高早停耐心，以及显式开启速度跟踪，其他配置仍严格核对。不重新扫描数据，缓存继续复用。

## 速度指标和独立checkpoint

`--track-velocity`（Slurm环境 `CR15_TRACK_VELOCITY=1`）新增每轮验证速度向量pooled relative L2记录和best_velocity.pt，始终只用验证集选优。Plateau和原best.pt继续根据原五场normalized MSE，保持原调度策略。best_velocity.pt为独立推理checkpoint；断点续训继续使用last.pt。

初次启用时，只对当前可用的原best.pt与last.pt做验证评价，建立初始速度最佳；不声称找到了前800轮所有历史模型中的速度最佳。之后每轮检查速度指标。速度最佳分数保存在last.pt，支持中途精确续训。

评价函数直接从当前预测/真值计算五场pooled relative L2、VRMSE=RMSE/std(test truth)，以及联合u/v/w的速度向量relative L2。JSON与日志值为小数，乘100得到百分比；全节点汇总，包含边界与棱角，不是逐算例百分比的平均。零参考范数或零方差字段返回null。

最终保留两套结果：

- `report.json`、`predictions/`：原五场MSE选出的模型。
- `report_velocity.json`、`predictions_velocity/`：验证速度向量relative L2选出的模型。

两套报告都包含相对L2和VRMSE；测试集均在训练结束、各模型冻结后才评价，不用于调度或选择。速度结果日志 `CR15 velocity complete` 同时打印向量及各场指标。新增预测文件会占用额外磁盘空间。

## 验证

CPU测试覆盖物理指标与NumPy直接计算一致、速度选优、DDP、中途精确续训、旧checkpoint增加轮数/提高早停耐心/开启跟踪、三组fork不覆盖源目录、Slurm参数及残留环境清理。真实CR15续训需在集群运行上述命令。
