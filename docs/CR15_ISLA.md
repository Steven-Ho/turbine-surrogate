# CR15 ISLA

The CR15 trainer can run NVIDIA PhysicsNeMo's experimental ISLA volume model via
`--model ISLA`. It predicts the usual five fields at the original CR15 output
points and uses the existing validation selection, reports, and DDP training.
The architecture comes from [PhysicsNeMo v2.3.0](https://github.com/NVIDIA/physicsnemo/tree/v2.3.0/physicsnemo/experimental/models/isla)
(Apache-2.0). The adapter uses the published interior model API.

## Runtime

Use a separate environment with `nvidia-physicsnemo==2.3.0` and its upstream
requirements, including Python 3.11+ and PyTorch 2.13+. Install the project
requirements compatible with that environment, including PyTorch Geometric,
rather than resolving the project's legacy NumPy and VTK pins together with
PhysicsNeMo. Run from the repository with `PYTHONPATH=$PWD`. Use the existing
CR15 environment for boundary preparation if needed. The existing Python 3.10
Metax environment does not satisfy the ISLA release requirements. GPU backend
compatibility must be checked separately on the intended hardware.

## One-card runtime probe

The probe uses a synthetic closed tetrahedron and needs no CR15 data. It forces
the official reference kernels and exact boundary reads by default. On a supported
NVIDIA runtime, save FP32 outputs, gradients, and parameters after one SGD step:

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/isla/python scripts/probe_isla_runtime.py \
  --output runs/isla_nvidia_reference
```

Use a single card on the cluster to try the candidate runtime. To compare the
same initial weights and tensors, copy the NVIDIA `probe.pt` to the cluster
and pass it as `--reference`:

```bash
mkdir -p logs
ISLA_PYTHON=/path/to/isla/python sbatch scripts/slurm_cr15_isla_probe.sh \
  --reference /path/to/isla_nvidia_reference/probe.pt
```

Omit the reference argument for an independent environment check. The default
cluster interpreter is the existing `turbine-metax` environment.
`runs/cr15_isla_probe_<jobid>/status.json` records the failing stage if the
runtime stops. After the exact-read probe passes, run a new reference with
`--theta 1` and compare that mode separately before trying CR15.

## Portable PyTorch backend for Metax

The initial port targets fixed three-dimensional meshes, scalar global inputs
and the five CR15 outputs. It uses the upstream eager slice blocks and replaces
the accelerated boundary search and read with chunked PyTorch. It retains the
same weight names for this subset and uses no PhysicsNeMo, Warp, Triton, or
TensorDict imports in the portable model.

After copying the official exact reference archive to the cluster, use the existing
Metax runtime for a one-card FP32 parity probe:

```bash
mkdir -p logs
sbatch scripts/slurm_cr15_isla_probe.sh --backend portable \
  --reference /path/to/reference-exact/probe.pt
```

The training flag is `--model ISLA --isla-backend portable`. Start with
`--scale small --amp off`. This version reads every boundary triangle for every
query (`theta=0`). Set `--isla-boundary-tokens` to cover all triangles for the
sample. This check avoids silently dropping surfaces: boundary token sampling
and approximate tree reads are not implemented in the port. Query chunks bound
pair working memory, but the search and read still scale with query count times
triangle count. Use small cases for the initial capacity test. The fixed-geometry
normal at tied closest features uses one face rather than upstream's certified
tie construction. No boundary-coordinate gradients are implemented.

### Sequential Slurm jobs

```bash
bash scripts/submit_cr15_isla_parity.sh
```

The first job requests only CPU resources and generates the official exact-read
reference. Set `ISLA_CPU_PYTHON` to a prepared official CPU interpreter, or
`ISLA_CPU_BOOTSTRAP` to a Python 3.11+ executable if `python3.11` is not on the
job PATH. If neither is set and `python3.11` is missing, the CPU job provisions
Python 3.11 with uv. This needs access to the Python distribution download host
and the package indexes. A prepared interpreter avoids these downloads.

The second job uses one Metax GPU, depends on successful completion of the CPU
job, and compares against its `reference-exact/probe.pt`. The run root records
both IDs in `jobs.tsv` and both stages record `status.json`.

## Single-card capacity on a native CR15 case

```bash
bash scripts/submit_cr15_isla_capacity.sh "$HOME/Dataset/CR15_stator_400_MAP_results"
```

A CPU job extracts the closed exterior of the native fluid volume and produces
a coarsened, topology-preserving surface alongside the full surface. The
dependent GPU job uses one Metax card and benchmarks 16, 64 and 256 nested
native fluid cell-centre queries on both surfaces with the portable FP32 model.
The directory form selects `CR15S/mesh/CR15S_0001/inmeshcfd.xyz`. A native MAP or
CGNS file can also be passed directly. Pass `--queries` or `--surfaces` to
change the tested sizes.

Each case is timed from fresh weights for one forward and one backward/SGD
step. The probe treats the exterior as one boundary and uses squared output
only to drive backward. It measures capacity, not CFD accuracy or the
correctness of physical boundary-condition labels. Read `mesh/geometry.json`
and `probe/status.json` under the run root for actual triangle counts, time
and peak allocated GPU memory.

## Boundary data

Export the native fluid boundary at full surface resolution as named
`<case>/<patch>.vtp` meshes in metres, using the same case names as the prepared
CR15 cache. Keep the inlet, outlet, walls, and both periodic cuts as distinct
condition types, with consistent names across cases. The native exports must have
correct face membership and winding. ISLA expects normals pointing **into the
fluid**. The converter's `--flip` reverses every patch if the source uses outward
normals. It checks triangle geometry and the presence of every declared patch,
but cannot infer boundary labels, orientation, or periodic correspondence from
unlabelled points. Names shown here must match the actual exports.

```bash
PYTHONPATH="$PWD" python scripts/prepare_cr15_isla_boundaries.py \
  --prepared runs/cr15_prepared_v1 \
  --surfaces /path/to/native_boundary_exports \
  --output runs/cr15_isla_boundaries \
  --patches inlet outlet blade hub shroud periodic_a periodic_b
```

Alternatively, provide `patches.json` containing the ordered list of patch
names plus one `<case>.npz` per prepared case. Each NPZ contains `points`
(`N x 3`, metres), `triangles` (`M x 3`, zero-based), and `patch_ids` (`M`,
zero-based indices into `patches.json`). No solved field values enter these
files. The six declared CR15 solver conditions are case-level scalar inputs.
The datasets used here have fixed conditions. This first adapter does not
encode periodic face pairing explicitly.

## Training

From the ISLA environment, a one-update capacity probe is:

```bash
PYTHONPATH="$PWD" python scripts/train_cr15.py \
  --model ISLA --scale small --amp off --batch-cases 1 \
  --prepared runs/cr15_prepared_v1 --isla-boundary-root runs/cr15_isla_boundaries \
  --isla-boundary-tokens 4096 --isla-train-queries 1024 \
  --max-updates 1 --output runs/cr15_isla_capacity
```

After the probe, use a fresh output directory, remove `--max-updates`, and
choose the training budget. Use `--track-velocity` for velocity-selected
checkpoints and `torchrun` with the same CR15 entry point for DDP. Training
samples query points reproducibly by case and epoch according to
`--isla-train-queries`; set it to 0 to train on every point. Validation and test
evaluate every original point by default. Set `--isla-eval-queries` to use a
fixed, reproducible subset per case in validation, test and baseline evaluation. The number of boundary tokens and
`--isla-chunk-pairs` control cost independently of query sampling. The model
uses a shared velocity scale internally and maps the outputs back to the
established CR15 normalized target representation for loss and scoring.

### Full CR15 split on Metax

From the project root on the cluster, submit the boundary preparation and
dependent training jobs together.

```bash
bash scripts/submit_cr15_isla_train.sh "$HOME/Dataset/CR15_stator_400_MAP_results/"
```

The launcher uses the existing prepared CR15 split at
`runs/cr15_prepared_v1`. Set `CR15_PREPARED` to use another prepared cache.
The CPU job extracts and validates the closed exterior of every prepared case
and retains approximately 5% of its original triangles. It gives every
triangle the same boundary type. The job needs the native MAP volume for
every case in the split.

The training job starts after successful preparation. It uses two exclusive
nodes with eight GPUs each, portable ISLA small in FP32, fresh weights, seed
42, and a budget of 400 epochs. It draws up to 256 training queries per case
and epoch. Each validation, test and baseline case uses up to 1,024 fixed
points. The target is the existing five CFD fields. The velocity-selected
report therefore describes sampled query points across the full prepared
split. Use the full-surface, named boundary exports described above when
testing physically distinct boundary inputs.

The launcher prints both Slurm IDs and the run directory. Find the IDs in
`jobs.tsv`, geometry counts in `boundaries/summary.json`, Slurm output in
`logs/cr15_isla_train_<job-id>.out`, and scores in `ISLA/report_velocity.json`.

Reuse the boundary cache from a completed preparation job for optimizer and
model comparisons. Point `CR15_ISLA_BOUNDARY_ROOT` at the existing
`boundaries` directory inside that run. The launcher submits only the GPU job
and creates a fresh training directory. Training checks the prepared split
identity and the presence of each case file. Rebuild the cache if the native
geometry, boundary labels, or decimation settings change.

```bash
CR15_ISLA_BOUNDARY_ROOT=runs/EXISTING_RUN/boundaries \
  bash scripts/submit_cr15_isla_train.sh --learning-rate 0.001 --beta2 0.95
```

### Parameter- and supervision-matched comparison with GeoTransolver

Run from the cluster checkout with the completed single-type MAP boundary
cache from a previous ISLA run.

```bash
bash scripts/submit_cr15_isla_geo_matched.sh runs/EXISTING_RUN/boundaries
```

This submits two independent jobs with no Slurm dependency, each requesting
two exclusive eight-GPU nodes. Both train from fresh weights for 400 epochs
with global batch 16, seed 42, FP32, Adam at LR 0.001 with betas (0.9, 0.95),
the same plateau scheduler and the same normalized five-field MSE.
ISLA uses width 104, three layers and 32 slices, with 787,064 trainable
parameters for this boundary schema. GeoTransolver base has 798,953.

Both jobs supervise the same 2,048 nodes per case and epoch and score the
same fixed 4,096 nodes per validation, test and baseline case. GeoTransolver
still sees the full point cloud, without point-type features. ISLA sees
the cached boundary mesh and evaluates only the chosen queries. These inputs
retain each architecture's geometry representation. The comparison matches
supervised points and optimizer updates. Each architecture can have different
wall time and memory use.

Use `--dry-run` before the boundary path to inspect both submissions. Set
`CR15_MATCH_TRAIN_QUERIES` and `CR15_MATCH_EVAL_QUERIES` to change the shared
budgets. The run root contains `jobs.tsv` and two model output directories
under `isla/` and `geo/`. Each contains MSE- and velocity-selected reports.

### Full-resolution named-boundary comparison

For the CR15 MAP release, submit an offline CPU export from the project root.

```bash
mkdir -p logs
sbatch --job-name=cr15_export_named \
  --output=logs/cr15_export_named_%j.out --error=logs/cr15_export_named_%j.err \
  scripts/slurm_cr15_isla_map_boundaries.sh --export-map-named \
  --raw "$HOME/Dataset/CR15_stator_400_MAP_results" \
  --prepared runs/cr15_prepared_v1 \
  --output "$HOME/Dataset/CR15_named_boundaries"
```

The exporter uses the logical MAP block ends and endwalls, checks reciprocal
periodic vertex matches using `blade.geomTurbo`, and assigns the remaining
exterior triangles to the blade. It stops on missing files or invalid
classification and publishes the export directory after all cases pass.
`summary.json` records per-patch counts, enclosed volumes, and periodic match
errors. These are inferred labels from the native geometry and block layout.
The classification was checked on six local CR15S and CR15W samples.

Export the seven native boundary patches in metres for each prepared case,
using `<case>/<patch>.vtp` and the stems `inlet`, `outlet`, `blade`, `hub`,
`shroud`, `periodic_a`, and `periodic_b`. The patches must together form the
closed fluid exterior, with matching shared vertex coordinates and consistent
winding. The packer validates closure and orients the combined surface into
the fluid without decimating it. Patch names encode boundary categories.
Operating conditions remain the six existing case-level scalars. The portable
model does not explicitly encode periodic face pairing.

```bash
bash scripts/submit_cr15_isla_named_pair.sh /path/to/native_vtp_exports
```

Two independent GPU jobs start once the shared CPU preparation job succeeds.
Each uses two exclusive eight-GPU nodes. The first keeps the previous
parameter-matched architecture (width 104, three layers, 32 slices) and the
second uses width 128, four layers, 64 slices. Both preserve the previous run's
2,048 training points and 4,096 evaluation points per case, seed, Adam
configuration, and 400-epoch target. The named boundary embedding contributes
additional parameters to both models.

`CR15_ISLA_NAMED_TIME` sets the GPU job time limit, which defaults to 24 hours.
The portable backend performs an exact boundary read. The full surface may
increase training time substantially, and the time to finish 400 epochs on
the native meshes has not been measured. `jobs.tsv` records both training IDs
and the boundary preparation ID. A dry run is available with `--dry-run`
before the path.

### Short BF16 and boundary-tree comparisons

Use the existing full-resolution named NPZ cache from the stopped or
completed named-boundary pair. The launcher submits three independent GPU
jobs with the matched architecture and fresh weights.

```bash
bash scripts/submit_cr15_isla_optimizations.sh runs/EXISTING_NAMED_RUN/boundaries
```

The runs share seed 42, LR 0.001, Adam beta2 0.95, batch 16, a budget of
8 epochs (104 updates), and 2,048 supervised / 4,096 evaluation nodes per
case. The groups are exact FP32, exact BF16 autocast, and tree FP32.
Each requests two exclusive eight-GPU nodes. Set `CR15_ISLA_OPT_EPOCHS`
for another short budget. Use `--dry-run` before the cache path to inspect
the submissions. See `jobs.tsv` under the new run root and compare
`rank0_seconds`, peak allocated memory and validation metrics at equal steps.

The experimental tree uses one level of spatial clusters per patch from
a per-case KD-tree. It retains individual triangles in nearby clusters
and pools distant clusters using their area-adjusted weights. Full-boundary
distance and direction calculations and boundary-side slice encoding are
kept. This is a portable two-level approximation with an opening criterion
of radius / distance, not the upstream multilevel fused implementation.
The BF16 arm uses eager execution. Both variants require a cluster benchmark
to establish their runtime and accuracy.

To run the 400-epoch matched/base64 comparison with the same tree approximation
as the short comparison, reuse the completed named NPZ cache:

```bash
bash scripts/submit_cr15_isla_named_pair.sh --tree --reuse-boundaries \
  runs/EXISTING_NAMED_RUN/boundaries
```

This submits only the two GPU jobs, both in FP32 with theta 1. Both start
from fresh weights, and validation and test also use theta 1.
