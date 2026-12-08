# CR15 S1 velocity/error fields

```bash
git pull
bash scripts/submit_cr15_s1_fields.sh \
 --run-root runs/cr15_geo_beta095_1600_<time_pid> \
 --raw-root "$HOME/Dataset/CR15_stator_400_MAP_results"
```

CPU only. Uses report_velocity.json/predictions_velocity for roles, regional and velocity. Default 3 test cases are selected once from the velocity model (low/median/high whole-case velocity RMSE) and reused for all models; five nominal spans .1/.3/.5/.7/.9 produce 45 figures. Add `--cases 26` for all test cases or `--models velocity` for one model.

Each radius is r_min+span*(r_max-r_min), computed from each case's original vertex grid about X. These are constant-radius S1 diagnostic surfaces; they are not a certified reproduction of the solver's possibly stream-surface-based span convention. Every block is cut at the same physical radius, rather than choosing different k planes or projecting a thick radial band.

vtkCutter intersects original structured volume cells with the cylinder, with the mesh's piecewise approximation of curved intersections. Output-cell interior values are mapped to original cells after checking output dimensions=vertex dimensions+1 and node-ID order. Truth speed, predicted speed, and norm(predicted velocity-truth velocity) are rendered as piecewise-constant cut-cell fields. Truth/prediction share a speed scale within each figure; error has its own scale. There is no scatter, Delaunay filling across blocks, Gouraud smoothing, or removal of a ring of cut cells at interfaces. Genuine field discontinuities and cell-scale prediction errors remain visible.

Output: runs/cr15_s1_fields_<timestamp>.zip with model/case/s1_<span>.png, sections.json and notes. Logs: logs/cr15_s1_fields_<jobid>.out/.err. No new training or inference. Requires existing VTK dependency and original inmeshcfd.xyz files. CPU runtime sources the project's optional OpenGL runtime environment for VTK library loading, but performs no GPU rendering.

Checks: local real CR15W_0001 grid cut (14,600 polygons at nominal 90% radius); prediction=truth gives exactly zero error; synthetic known velocity offset gives exactly 5 m/s on every cut cell; incompatible mesh/output dimensions rejected.

## 2026-12-08 面积评价更新

新增统一色标参数 `--speed-max 1200 --error-max 300`；色标上限外数值仅显示饱和，不裁剪统计值。新增sections.csv及面积加权向量RMSE、相对L2、P95、>50/>100/>300m/s面积比例。面积采用圆柱展开坐标多边形近似，细节及全部诊断结论见 [CR15_ANALYSIS_REPORT.md](CR15_ANALYSIS_REPORT.md)。已有只有PNG和最大误差的ZIP不能准确补算这些指标，需要重新运行绘图脚本读取网格/预测。
