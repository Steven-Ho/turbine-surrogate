"""Train seven models on prepared A-grade CR15 five-field caches."""
import argparse
import json
from datetime import timedelta
import os
from pathlib import Path
import torch
import torch.distributed as dist
from tfai.benchmarks.cr15 import load_prepared
from tfai.benchmarks.cr15_models import MODELS
from tfai.benchmarks.cr15_objective import DEFAULT_REGION_WEIGHTS,DEFAULT_FIELD_WEIGHTS
import math
from tfai.benchmarks.cr15_stability import STABILITY_KEYS,RECOVERY_KEYS
from tfai.benchmarks.cr15_training import train


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track-velocity',action='store_true')
    p.add_argument('--grad-recovery',action='store_true',help='Explicitly enable bounded rollback on consecutive gradient rejects')
    p.add_argument('--recovery-factor',type=float,default=.5)
    p.add_argument('--recovery-limit',type=int,default=3)
    p.add_argument('--recovery-interval',type=int,default=10)
    p.add_argument('--stability-logging',action='store_true')
    p.add_argument('--adaptive-grad-skip',action='store_true')
    p.add_argument('--grad-window',type=int,default=100)
    p.add_argument('--grad-warmup',type=int,default=20)
    p.add_argument('--grad-multiplier',type=float,default=5.)
    p.add_argument('--grad-mad-factor',type=float,default=6.)
    p.add_argument('--max-consecutive-skips',type=int,default=10)
    p.add_argument('--update-clip',type=float,default=0.,help='Module-relative actual Adam delta limit; 0 disables')
    p.add_argument('--update-param-floor',type=float,default=.001)
    p.add_argument('--point-types',action='store_true',help='Five geometry-only role one-hot channels (GeoTransolver)')
    p.add_argument('--loss-mode',choices=['node','regional'],default='node')
    p.add_argument('--region-weights',nargs=5,type=float,default=DEFAULT_REGION_WEIGHTS)
    p.add_argument('--field-weights',nargs=5,type=float,default=DEFAULT_FIELD_WEIGHTS)
    p.add_argument('--model',choices=MODELS,default='GeoTransolver')
    p.add_argument('--grid',type=int,default=64)
    p.add_argument('--pod-rank',type=int,default=32)
    p.add_argument('--geometry-bins',type=int,default=256)
    p.add_argument('--graph-owner-nodes',type=int,default=32768)
    p.add_argument('--graph-edge-chunk',type=int,default=131072)
    p.add_argument('--model-cache',type=Path,default=Path('runs/cr15_model_cache_v1'))
    p.add_argument('--prepared',type=Path,default=Path('runs/cr15_prepared_v1'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--backend')
    p.add_argument('--isla-backend', choices=('official', 'portable'), default='official')
    p.add_argument('--isla-boundary-root', type=Path, help='Named, oriented boundary meshes for CR15 ISLA')
    p.add_argument('--isla-boundary-tokens', type=int, default=8192)
    p.add_argument('--isla-tree-theta', type=float, default=0.,
                   help='Two-level spatial boundary approximation on the portable ISLA backend')
    p.add_argument('--isla-chunk-pairs', type=int, default=1048576)
    p.add_argument('--geo-train-queries', type=int, default=0, help='Supervised nodes per case; full geometry remains the input')
    p.add_argument('--geo-eval-queries', type=int, default=0, help='Fixed evaluation nodes per case; full geometry remains the input')
    p.add_argument('--isla-eval-queries', type=int, default=0, help='Fixed per-case evaluation query count; 0 uses the full case')
    p.add_argument('--isla-train-queries', type=int, default=2048, help='Per-case training queries; 0 uses the full case')
    p.add_argument('--ablation', choices=('full', 'no-neighbors', 'no-gale', 'nodewise'), default='full')
    p.add_argument('--neighbor-policy', choices=('nearest', 'stratified', 'warp-cpu'), default='nearest')
    p.add_argument('--scale',choices=['small','base','large','matched','base64'],default='base')
    p.add_argument('--amp',choices=['off','bf16'],default='bf16')
    p.add_argument('--epochs',type=int,default=400)
    p.add_argument('--epoch-budget',type=int,default=0)
    p.add_argument('--max-updates',type=int)
    p.add_argument('--batch-cases',type=int,default=16)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--largest-first',action='store_true')
    p.add_argument('--offload',action='store_true')
    p.add_argument('--chunk',type=int,default=32768)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--beta1',type=float,default=.9);p.add_argument('--beta2',type=float,default=.999)
    p.add_argument('--lr-schedule', choices=('plateau', 'cosine'), default='plateau')
    p.add_argument('--lr-patience',type=int,default=20);p.add_argument('--lr-factor',type=float,default=.5)
    p.add_argument('--lr-threshold',type=float,default=.001);p.add_argument('--lr-cooldown',type=int,default=5)
    p.add_argument('--min-lr',type=float,default=1e-6);p.add_argument('--patience',type=int,default=60)
    p.add_argument('--grad-clip',type=float,default=1.)
    p.add_argument('--checkpoint-every',type=int,default=10);p.add_argument('--log-every',type=int,default=1)
    p.add_argument('--stop-file',type=Path)
    args=p.parse_args()
    if min(args.epochs,args.batch_cases,args.chunk,args.threads,args.checkpoint_every,args.log_every,args.patience)<1:p.error('Counts must be positive')
    if args.epoch_budget<0 or args.max_updates is not None and args.max_updates<1:p.error('Invalid stopping budget')
    if not 0<=args.beta1<1 or not 0<=args.beta2<1 or not 0<args.min_lr<=args.learning_rate or args.grad_clip<=0:p.error('Invalid optimizer setting')
    if args.seed<0:p.error('seed must be nonnegative')
    if args.lr_patience<0 or args.lr_cooldown<0 or not 0<args.lr_factor<1 or args.lr_threshold<0:p.error('Invalid LR scheduler settings')
    if args.grid<32 or args.grid%16:p.error('UNet grid must be >=32 and divisible by 16')
    if min(args.pod_rank,args.geometry_bins,args.graph_owner_nodes,args.graph_edge_chunk)<1:p.error('Model sizes must be positive')
    if args.scale in ('matched', 'base64') and args.model != 'ISLA':
        p.error('The matched and base64 scales are specific to ISLA')
    if min(args.geo_train_queries, args.geo_eval_queries) < 0 or (
        args.model != 'GeoTransolver' and (args.geo_train_queries or args.geo_eval_queries)
    ):
        p.error('GeoTransolver query caps require --model GeoTransolver and nonnegative counts')
    if (not math.isfinite(args.isla_tree_theta) or args.isla_tree_theta < 0 or
            args.isla_tree_theta and (args.model != 'ISLA' or args.isla_backend != 'portable')):
        p.error('Positive tree theta requires the portable ISLA model')
    if args.model == 'ISLA':
        if not args.isla_boundary_root or min(args.isla_boundary_tokens, args.isla_chunk_pairs) < 1 or min(args.isla_train_queries, args.isla_eval_queries) < 0:
            p.error('ISLA requires --isla-boundary-root and valid query/boundary budgets')
        if args.point_types:
            p.error('ISLA reads named boundary meshes; --point-types is not an ISLA input')
    elif args.isla_boundary_root is not None or args.isla_backend != 'official':
        p.error('ISLA boundary and backend options require --model ISLA')
    if args.ablation != 'full' and args.model != 'GeoTransolver':
        p.error('--ablation is specific to GeoTransolver')
    if args.neighbor_policy != 'nearest' and args.model != 'GeoTransolver':
        p.error('--neighbor-policy is specific to GeoTransolver')
    if args.offload and args.model!='GeoTransolver':p.error('--offload is currently GeoTransolver-only')
    if args.point_types and args.model!='GeoTransolver':p.error('Point-type input currently supports GeoTransolver only')
    for weights in [args.region_weights,args.field_weights]:
        if not all(math.isfinite(w) and w>=0 for w in weights) or sum(weights)<=0:p.error('Weights must be finite, nonnegative with positive sum')
    if args.loss_mode!='regional' and args.region_weights!=DEFAULT_REGION_WEIGHTS:p.error('Custom region weights require --loss-mode regional')
    if not 1<=args.grad_warmup<=args.grad_window or args.max_consecutive_skips<1:p.error('Invalid gradient history/skip counts')
    if not all(math.isfinite(x) for x in [args.grad_multiplier,args.grad_mad_factor,args.update_clip,args.update_param_floor]) or args.grad_multiplier<=1 or args.grad_mad_factor<=0 or args.update_clip<0 or args.update_param_floor<=0:p.error('Invalid stability threshold')
    if args.lr_schedule == 'cosine' and args.grad_recovery:p.error('Cosine schedule does not support gradient recovery')
    if args.grad_recovery and not args.adaptive_grad_skip:p.error('--grad-recovery requires --adaptive-grad-skip')
    if not 0<args.recovery_factor<1 or min(args.recovery_limit,args.recovery_interval)<1:p.error('Invalid recovery settings')
    torch.set_num_threads(args.threads)
    if args.device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('GPU unavailable; no silent CPU fallback')
        local=int(os.environ.get('LOCAL_RANK','0'));torch.cuda.set_device(local);device=torch.device('cuda',local)
    else:device=torch.device('cpu')
    world=int(os.environ.get('WORLD_SIZE','1'))
    if world>1:dist.init_process_group(args.backend or ('nccl' if device.type=='cuda' else 'gloo'),timeout=timedelta(minutes=120))
    try:
        if world>1:
            packet=[None]
            if dist.get_rank()==0:
                try:packet[0]=dict(prepared=load_prepared(args.prepared))
                except Exception as error:packet[0]=dict(error=str(error))
            dist.broadcast_object_list(packet,src=0)
            if 'error' in packet[0]:raise ValueError(packet[0]['error'])
            prepared=packet[0]['prepared']
        else:prepared=load_prepared(args.prepared)
        if args.model == 'ISLA':
            summary_path = args.isla_boundary_root / 'summary.json'
            if summary_path.is_file():
                boundary_summary = json.loads(summary_path.read_text())
                if boundary_summary.get('cache_identity') != prepared['identity']:
                    raise ValueError('ISLA boundary cache belongs to a different prepared CR15 split')
                for paths in prepared['paths'].values():
                    for path in paths:
                        surface = args.isla_boundary_root / Path(path).name
                        if not surface.is_file():
                            raise FileNotFoundError(surface)
        excluded=['prepared','output','device','backend','resume','epoch_budget','max_updates','stop_file']
        config={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(args).items() if k not in excluded}
        if not (args.stability_logging or args.adaptive_grad_skip or args.update_clip):
            for key in STABILITY_KEYS:config.pop(key)
        if not args.grad_recovery:
            for key in RECOVERY_KEYS:config.pop(key)
        for key in ('geo_train_queries', 'geo_eval_queries'):
            if not config[key]:
                config.pop(key)
        if not args.isla_tree_theta:config.pop('isla_tree_theta')
        if not args.isla_eval_queries:config.pop('isla_eval_queries', None)
        if args.isla_backend == 'official':config.pop('isla_backend', None)
        if args.model != 'ISLA':
            for key in tuple(config):
                if key.startswith('isla_'): del config[key]
        if args.ablation == 'full':config.pop('ablation')
        if args.neighbor_policy == 'nearest':config.pop('neighbor_policy')
        if args.lr_schedule == 'plateau':config.pop('lr_schedule')
        if not args.track_velocity:config.pop('track_velocity')
        enhanced=args.point_types or args.loss_mode=='regional' or args.field_weights!=DEFAULT_FIELD_WEIGHTS
        if not enhanced:
            for key in ['point_types','loss_mode','region_weights','field_weights']:config.pop(key)
        if args.model=='GeoTransolver':
            # Preserve the existing GeoTransolver resume contract, unchanged.
            for key in ['model','grid','pod_rank','geometry_bins','graph_owner_nodes','graph_edge_chunk','model_cache']:config.pop(key)
        train(prepared,config,args.output/args.model,device,args.resume,args.epoch_budget,args.max_updates,args.stop_file)
    finally:
        if dist.is_initialized():dist.destroy_process_group()


if __name__=='__main__':main()
