"""Resumable whole-case CR15 training, single GPU or DDP with accumulation.

Global case batch is independent of GPU count. Losses use actual node counts.
Validation selects the checkpoint; test and independent baselines run only at
final completion. No fabricated wall-distance/near-wall metrics.
"""
from contextlib import nullcontext
import fcntl
import json
import math
from pathlib import Path
import resource
import signal
import socket
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from .cr15 import FIELDS,UNITS,CR15Normalizer,CR15Store
from .cr15_models import make_model,model_input
from .cr15_objective import RegionObjective,region_sse,ROLES
from .cr15_stability import GradientGuard,LayerClippedAdam,STABILITY_KEYS,RECOVERY_KEYS,RecoveryBuffer
from .fann_ddp import local_rng,restore_local_rng
from .fann_logging import print
from .fann_training import atomic_json,RunLockedError
from tfai.utils.random_utils import set_global_seed
from tfai.utils.torch_utils import atomic_torch_save


def topology():return (dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)
def reduce_sum(value):
    if dist.is_initialized():dist.all_reduce(value)
    return value

def gather(value):
    if not dist.is_initialized():return [value]
    values=[None]*dist.get_world_size();dist.all_gather_object(values,value);return values

def barrier():
    if dist.is_initialized():dist.barrier()

def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


def predict_queries(model, forward, norm, sample, rows, device):
    subset = subset_queries(sample, rows)
    if getattr(model, 'name', None) == 'ISLA':
        return subset, forward(model_input(model, norm, subset, device))
    prediction = forward(model_input(model, norm, sample, device))
    if not isinstance(rows, slice):
        prediction = prediction.index_select(0, torch.as_tensor(rows, device=device))
    return subset, prediction


def evaluate(model,norm,prepared,split,device,output=None,stop=lambda:False,objective=None):
    rank,world=topology();store=CR15Store(prepared['paths'][split]);channels=len(FIELDS)
    if not len(store):return None
    cap = getattr(model, 'eval_query_cap', 0)
    model.eval();totals=np.zeros(channels*4+3,dtype='float64');rows=[]
    region_totals=np.zeros((5,5));region_counts=np.zeros(5)
    with torch.inference_mode():
        for start in range(0,len(store),world):
            if stop():return None
            index=start+rank
            if index<len(store):
                sample = store[index]
                query = query_rows(42, 0, index, len(sample['coordinates']), cap)
                sample, prediction = predict_queries(model, model, norm, sample, query, device)
                if prediction.shape!=sample['targets'].shape or not torch.isfinite(prediction).all():raise ValueError('Invalid prediction')
                target=norm.target(sample,device)
                normalized_sse=float((prediction-target).double().square().sum())
                if objective is not None:
                    roles=torch.as_tensor(norm.roles(sample['source'])[query].astype('int64'),device=device)
                    region_totals+=region_sse(prediction.double(),target.double(),roles).cpu().numpy()
                    region_counts+=np.bincount(roles.cpu().numpy(),minlength=5)
                physical=norm.decode(prediction);truth=sample['targets'];n=len(truth)
                # Bounded float64 temporaries; no all-case stacking.
                sse=np.zeros(channels);absolute=np.zeros(channels);total=np.zeros(channels);square=np.zeros(channels)
                for begin in range(0,n,65536):
                    a=truth[begin:begin+65536].astype('float64');error=physical[begin:begin+65536].astype('float64')-a
                    sse+=(error**2).sum(0);absolute+=np.abs(error).sum(0);total+=a.sum(0);square+=(a**2).sum(0)
                totals+=np.r_[sse,absolute,total,square,normalized_sse,n,1]
                row=dict(source=sample['source'],sample=Path(sample['source']).stem,nodes=n,
                         rmse=np.sqrt(sse/n).tolist(),mae=(absolute/n).tolist())
                if output is not None:
                    folder=Path(output)/f'rank_{rank:05d}'/f'case_{index:05d}';folder.mkdir(parents=True,exist_ok=True)
                    path=folder/'prediction_00000.npz';temporary=folder/'prediction_00000.tmp.npz'
                    np.savez_compressed(temporary,prediction=physical,original_node_ids=sample['original_node_ids'],
                                        output_names=np.array(FIELDS),source=np.array(sample['source']))
                    temporary.replace(path);row['prediction_file']=str(path.resolve())
                rows.append(row)
    values=reduce_sum(torch.tensor(totals,device=device)).cpu().numpy()
    sse,absolute,total,square=np.split(values[:channels*4],4);normalized_sse,count,cases=values[-3:]
    denominator=square-total**2/count
    all_rows=[r for packet in gather(rows) for r in packet]
    result=dict(fields=FIELDS,units=UNITS,nodes=int(count),cases=int(cases),
        normalized_mse=float(normalized_sse/(count*channels)),rmse=np.sqrt(sse/count).tolist(),
        mae=(absolute/count).tolist(),r2=[float(1-a/b) if b>0 else None for a,b in zip(sse,denominator)],
        relative_l2=[float(math.sqrt(a/b)) if b>0 else None for a,b in zip(sse,square)],
        vrmse=[float(math.sqrt(a/b)) if b>0 else None for a,b in zip(sse,denominator)],
        velocity_vector_relative_l2=float(math.sqrt(sse[:3].sum()/square[:3].sum())) if square[:3].sum()>0 else None,
        samples=sorted(all_rows,key=lambda row:row['source']))
    if cap:
        result['query_cap_per_case'] = cap
    if objective is not None:
        packed=reduce_sum(torch.tensor(np.r_[region_totals.ravel(),region_counts],device=device)).cpu().numpy()
        result['training_objective']=objective.summary(packed[:25].reshape(5,5),packed[25:])
    return result


def train(prepared,config,folder,device,resume=False,epoch_budget=0,max_updates=None,stop_file=None):
    rank,world=topology();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    lock=None;error=None
    if rank==0:
        try:
            lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:error='Another process holds '+str(folder)
        except Exception as exception:error=str(exception)
    errors=gather(error)
    if any(errors):
        if lock:lock.close()
        raise RunLockedError(str(errors))
    try:return _train(prepared,config,folder,device,resume,epoch_budget,max_updates,stop_file)
    finally:
        if lock:lock.close()


def query_rows(seed, epoch, case, nodes, cap):
    if not cap or nodes <= cap:
        return slice(None)
    rng = np.random.default_rng([seed, epoch, case])
    return np.sort(rng.choice(nodes, size=cap, replace=False))


def subset_queries(sample, rows):
    if isinstance(rows, slice):
        return sample
    return dict(sample, coordinates=sample['coordinates'][rows], targets=sample['targets'][rows],
                original_node_ids=sample['original_node_ids'][rows])


def _train(prepared,config,folder,device,resume,epoch_budget,max_updates,stop_file):
    cosine = config.get('lr_schedule') == 'cosine'
    rank,world=topology();last=folder/'last.pt';best_path=folder/'best.pt'
    name=config.get('model','GeoTransolver')
    query_cap = config.get('isla_train_queries', 0) if name == 'ISLA' else config.get('geo_train_queries', 0)
    if world>config['batch_cases']:raise ValueError('GPU count exceeds configured global batch_cases')
    if not resume and (last.exists() or best_path.exists()):raise ValueError('Existing experiment: use --resume or a new output')
    saved=torch.load(last,map_location='cpu',weights_only=False) if resume else None
    if saved:
        if saved.get('schema')!='cr15-training-v1' or saved['cache_identity']!=prepared['identity']:
            raise ValueError('Checkpoint/cache identity differs')
        for key in ('isla_eval_queries', 'geo_train_queries', 'geo_eval_queries', 'isla_tree_theta'):
            if config.get(key, 0) != saved['config'].get(key, 0):
                raise ValueError('Resume configuration changed: ' + key)
        if cosine != (saved['config'].get('lr_schedule') == 'cosine'):
            raise ValueError('Resume configuration changed: lr_schedule')
        if saved['config'].get('track_velocity',False) and not config.get('track_velocity',False):raise ValueError('Resume configuration changed: track_velocity')
        migration=config.get('grad_recovery',False) and not saved['config'].get('grad_recovery',False)
        for key,value in config.items():
            if migration and key in RECOVERY_KEYS:continue
            if key=='track_velocity' and value is True and not saved['config'].get(key,False):continue
            if key=='patience' and config['epochs']>saved['config']['epochs'] and value>=saved['config']['patience']:continue
            if key not in ['epochs','threads'] and saved['config'].get(key)!=value:
                raise ValueError('Resume configuration changed: '+key)
        if cosine and config['epochs'] != saved['config']['epochs']:
            raise ValueError('Cosine resume requires the original epoch budget')
        if saved['completed_epochs']>config['epochs']:raise ValueError('Target epochs precede checkpoint')
    norm=CR15Normalizer(prepared,config.get('point_types',False))
    enhanced=any(key in config for key in ['point_types','loss_mode','field_weights'])
    objective=RegionObjective(config) if enhanced else None
    if saved and saved['normalization']!=norm.state():raise ValueError('Train-only normalization differs')
    if rank==0:atomic_json(dict(config=config,cache_identity=prepared['identity'],prepared_root=prepared['root'],
        normalization=norm.state(),fields=FIELDS,units=UNITS,world_size=world,
        input_names=(['boundary_meshes', 'prediction_points'] if name == 'ISLA' else
                     ['x','y','z']+(['role_'+name for name in ROLES] if config.get('point_types',False) else []))
                    +prepared['contract']['boundary_names']),folder/'configuration.json')
    set_global_seed(config['seed'])
    model=make_model(prepared,config,saved).to(device)
    if name == 'GeoTransolver':
        model.eval_query_cap = config.get('geo_eval_queries', 0)
    if rank == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f'CR15 {name} trainable_parameters={trainable}', flush=True)
    if saved:model.load_state_dict(saved['state_dict'],strict=True)
    ddp=DDP(model,device_ids=[device.index] if device.type=='cuda' else None) if world>1 else None
    guard=GradientGuard(config) if any(key in config for key in STABILITY_KEYS) else None
    if config.get('update_clip',0):
        optimizer=LayerClippedAdam(model.named_parameters(),ratio=config['update_clip'],param_floor=config.get('update_param_floor',.001),
                                  lr=config['learning_rate'],betas=(config['beta1'],config['beta2']))
    else:optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],betas=(config['beta1'],config['beta2']))
    if cosine:
        updates_per_epoch = math.ceil(len(prepared['paths']['train']) / config['batch_cases'])
        total_updates = config['epochs'] * updates_per_epoch
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_updates - 1), eta_min=config['min_lr'])
    else:
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config['lr_factor'],
            patience=config['lr_patience'],threshold=config['lr_threshold'],threshold_mode='rel',
            cooldown=config['lr_cooldown'],min_lr=config['min_lr'])
    epoch=position=step=bad=0;best=math.inf;history=[];pending_sum=0.;pending_elements=0;elapsed=0.
    pending_region_sse=np.zeros((5,5));pending_region_counts=np.zeros(5)
    set_global_seed(config['seed']+rank)
    if saved:
        optimizer.load_state_dict(saved['optimizer_state_dict']);scheduler.load_state_dict(saved['scheduler_state_dict'])
        if guard is not None:guard.load_state_dict(saved['stability_state'])
        epoch=saved['completed_epochs'];position=saved['position'];step=saved['global_step']
        bad=saved['early_stopping_counter'];best=saved['best_score'];history=saved['history']
        pending_sum=saved['pending_sum'];pending_elements=saved['pending_elements'];elapsed=saved['training_seconds']
        if objective is not None:
            pending_region_sse=np.asarray(saved['objective_state']['sse'],dtype=float)
            pending_region_counts=np.asarray(saved['objective_state']['counts'],dtype=float)
        if saved['world_size']==world:restore_local_rng(saved['rng_states'][rank],device)
        elif rank==0:print('CR15 resume: GPU count changed; global case batch retained, exact numerical trajectory not guaranteed',flush=True)
    if epoch and not best_path.is_file():raise ValueError('Missing best validation checkpoint')
    recovery=RecoveryBuffer(config,saved.get('recovery_state') if saved else None) if config.get('grad_recovery',False) else None
    if recovery is not None and not recovery.snapshots:
        if saved and best_path.is_file():
            anchor=torch.load(best_path,map_location='cpu',weights_only=False)
            recovery.snapshots=[dict(model=anchor['state_dict'],optimizer=anchor['optimizer_state_dict'],
                window=(anchor.get('stability_state') or {}).get('window',[]),step=anchor['global_step'])]
            if rank==0:atomic_json(dict(old_config=saved['config'],new_config=config,anchor_step=anchor['global_step']),folder/'recovery_migration.json')
        else:recovery.capture(model,optimizer,guard,step,force=True)
    stores={split:CR15Store(paths) for split,paths in prepared['paths'].items()}
    initial_epoch=epoch;updates=0;started=time.perf_counter();stop_local=False;finalizing=False
    track_velocity=config.get('track_velocity',False);velocity_path=folder/'best_velocity.pt'
    velocity_best=saved.get('best_velocity_score',math.inf) if saved else math.inf
    velocity_initialized=not track_velocity or not saved or (saved['config'].get('track_velocity',False) and saved.get('velocity_tracking_initialized',True))
    previous={}
    def handler(_number,_frame):
        nonlocal stop_local
        stop_local=True
    for number in [signal.SIGTERM,signal.SIGINT]:previous[number]=signal.signal(number,handler)
    def wants_stop():
        local=stop_local or (folder/'STOP').exists() or (stop_file is not None and Path(stop_file).exists())
        flag=torch.tensor(int(local),device=device)
        if world>1:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        return bool(flag.item())
    def capacity():
        return dict(rank=rank,host=socket.gethostname(),device=str(device),torch=torch.__version__,gpu_peak_GiB=torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0.,
                    process_peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    def status(state,**extra):
        if rank==0:atomic_json(dict(state=state,model=name,dataset='CR15',completed_epochs=epoch,
            global_step=step,position=position,world_size=world,global_batch_cases=config['batch_cases'],
            best_validation_loss=best if math.isfinite(best) else None,**extra),folder/'status.json')
    def save(path):
        states=gather(local_rng(device))
        if rank==0:
            atomic_torch_save(dict(schema='cr15-training-v1',model=name,fields=FIELDS,
                cache_identity=prepared['identity'],config=config,normalization=norm.state(),
                state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),
                completed_epochs=epoch,position=position,global_step=step,best_score=best,early_stopping_counter=bad,
                pending_sum=pending_sum,pending_elements=pending_elements,history=history,
                best_velocity_score=velocity_best,velocity_tracking_initialized=velocity_initialized,
                recovery_state=recovery.state_dict() if recovery is not None else None,
                stability_state=guard.state_dict() if guard is not None else None,
                objective_state=dict(sse=pending_region_sse.tolist(),counts=pending_region_counts.tolist()) if objective else None,
                training_seconds=elapsed+time.perf_counter()-started,rng_states=states,world_size=world),path)
        barrier()
    def save_velocity(score,source_epoch,source=None):
        if rank==0:
            atomic_torch_save(dict(schema='cr15-velocity-best-v1',state_dict=source['state_dict'] if source else model.state_dict(),
                config=config,normalization=norm.state(),cache_identity=prepared['identity'],fields=FIELDS,
                completed_epochs=source_epoch,validation_velocity_vector_relative_l2=score),velocity_path)
        barrier()
    def interrupted(reason):
        if not finalizing:save(last)
        stats=gather(capacity());status('interrupted',stop_reason=reason,capacity=stats)
        if rank==0:print(f'CR15 planned/safe stop: reason={reason}, epoch={epoch}, step={step}, capacity={stats}',flush=True)
        return dict(state='interrupted',stop_reason=reason,global_step=step)
    try:
        if rank==0:
            query_log = f'sampled cases (up to {query_cap} points)' if query_cap else 'full cases'
            print(f'CR15 {name} scale={config["scale"]} fields=5 global_conditions=6 world_size={world} global_batch<={config["batch_cases"]} {query_log}; gradient accumulation, {"regional weighted loss" if objective is not None and objective.mode=="regional" else "node-weighted loss"}; amp={config["amp"]}',flush=True)
            if config.get('ablation') or config.get('neighbor_policy'):
                print(f"CR15 ablation={config.get('ablation', 'full')} neighbor_policy={config.get('neighbor_policy', 'nearest')} "
                      f"parameters={sum(p.numel() for p in model.parameters())}", flush=True)
            print(f'CR15 cache reused: train={len(stores["train"])} valid={len(stores["valid"])} test={len(stores["test"])} baseline={len(stores["baseline"])}; train-only statistics; no raw-file scan',flush=True)
            if cosine:
                print(f'LR schedule: cosine over {total_updates} optimizer updates, min_lr={config["min_lr"]}', flush=True)
            print(f'Adam lr={optimizer.param_groups[0]["lr"]} betas={optimizer.param_groups[0]["betas"]}; LR patience={config["lr_patience"]} threshold={config["lr_threshold"]}',flush=True)
        if rank==0 and objective is not None:
            print(f'CR15 role inputs={config.get("point_types",False)}; loss_mode={objective.mode}; region_weights={objective.regions.tolist()}; field_weights={objective.fields.tolist()}; selection remains unweighted validation normalized MSE',flush=True)
        if rank==0 and guard is not None:
            print(f'CR15 stability: adaptive_skip={config.get("adaptive_grad_skip",False)} warmup={config.get("grad_warmup",20)} window={config.get("grad_window",100)} norm_multiplier={config.get("grad_multiplier",5.)} mad_factor={config.get("grad_mad_factor",6.)} update_clip={config.get("update_clip",0)}; skip consumes cases without Adam/moment update',flush=True)
        if rank==0 and recovery is not None:print(f'CR15 recovery enabled: factor={config.get("recovery_factor",.5)} limit={config.get("recovery_limit",3)} interval={config.get("recovery_interval",10)} anchor_steps={[a["step"] for a in recovery.snapshots]}',flush=True)
        if track_velocity and not velocity_initialized:
            # On migration compare both available checkpoints, using validation only.
            if saved:
                if best_path.is_file():
                    candidate=torch.load(best_path,map_location='cpu',weights_only=False)
                    model.load_state_dict(candidate['state_dict'])
                    scored=evaluate(model,norm,prepared,'valid',device,stop=wants_stop)
                    if scored is None:
                        model.load_state_dict(saved['state_dict'])
                        return interrupted('signal_or_stop_file')
                    velocity_best=scored['velocity_vector_relative_l2'];save_velocity(velocity_best,candidate['completed_epochs'],candidate)
                    model.load_state_dict(saved['state_dict'])
                scored=evaluate(model,norm,prepared,'valid',device,stop=wants_stop)
                if scored is None:return interrupted('signal_or_stop_file')
                score=scored['velocity_vector_relative_l2']
                if score<velocity_best:velocity_best=score;save_velocity(score,epoch)
            velocity_initialized=True
        if track_velocity and math.isfinite(velocity_best) and not velocity_path.is_file():raise ValueError('Missing best_velocity.pt')
        status('training');save(last)
        while epoch<config['epochs'] and bad<config['patience']:
            order=(sorted(range(len(stores['train'])),key=lambda i:(-prepared['nodes']['train'][i],i)) if config['largest_first'] else
                   torch.randperm(len(stores['train']),generator=torch.Generator().manual_seed(config['seed']+epoch)).tolist())
            while position<len(order):
                if wants_stop():return interrupted('signal_or_stop_file')
                if max_updates is not None and updates>=max_updates:return interrupted('update_budget')
                model.train()
                if ddp:ddp.train()
                optimizer.zero_grad(set_to_none=True);synchronize(device);batch_started=time.perf_counter()
                selected=order[position:position+config['batch_cases']]
                case_sizes = prepared['nodes']['train']
                elements = sum((min(case_sizes[i], query_cap) if query_cap else case_sizes[i]) * len(FIELDS)
                               for i in selected)
                rows_by_case = {i: query_rows(config['seed'], epoch, i, case_sizes[i], query_cap)
                                for i in selected[rank::world]}
                total_squared=torch.zeros((),device=device,dtype=torch.float64)
                micros=math.ceil(len(selected)/world)
                if objective is not None:
                    counts=np.zeros(5,dtype=np.int64)
                    for index, rows in rows_by_case.items():
                        path = prepared['paths']['train'][index]
                        if isinstance(rows, slice):
                            counts += norm.role_cache().counts(path)
                        else:
                            counts += np.bincount(norm.roles(path)[rows], minlength=5)
                    batch_counts=reduce_sum(torch.as_tensor(counts,device=device))
                    if int(batch_counts.sum())*5!=elements:raise ValueError('Global region counts differ from actual selected cases')
                    coefficients=objective.coefficients(batch_counts)
                    batch_sse=torch.zeros((5,5),device=device,dtype=torch.float64)
                for micro in range(micros):
                    slot=micro*world+rank
                    context=ddp.no_sync() if ddp is not None and micro<micros-1 else nullcontext()
                    with context:
                        if slot<len(selected):
                            index = selected[slot]
                            rows = rows_by_case[index]
                            sample, prediction = predict_queries(
                                model, ddp or model, norm, stores['train'][index], rows, device)
                            target=norm.target(sample,device)
                            squared=(prediction-target).square().sum()
                            if objective is not None:
                                roles=torch.as_tensor(norm.roles(sample['source'])[rows].astype('int64'),device=device)
                                local_sse=region_sse(prediction,target,roles)
                        else:
                            index = order[0]
                            rows = query_rows(config['seed'], epoch, index, case_sizes[index], query_cap)
                            _, prediction = predict_queries(
                                model, ddp or model, norm, stores['train'][index], rows, device)
                            squared=prediction.sum()*0.
                            if objective is not None:local_sse=prediction.new_zeros((5,5))+squared
                        # DDP divides gradients by world; undo that once, including tail batches.
                        if objective is None:(squared*(world/elements)).backward()
                        else:((local_sse*coefficients).sum()*world).backward()
                        if objective is not None:batch_sse+=local_sse.detach().double()
                        total_squared+=squared.detach().double()
                reduce_sum(total_squared)
                if objective is not None:
                    reduce_sum(batch_sse)
                finite_loss=bool(torch.isfinite(total_squared))
                skip=False;decision={};layer_stats=None
                if guard is None:
                    if not finite_loss:raise ValueError('Nonfinite training loss')
                    torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'],error_if_nonfinite=True)
                else:
                    # Returned norm is BEFORE ordinary clipping. DDP gradients have already synchronized.
                    raw_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['grad_clip'],error_if_nonfinite=False)
                    norm_max=raw_norm.detach().double().nan_to_num(nan=float("inf"),posinf=float("inf"),neginf=float("inf"))
                    if world>1:dist.all_reduce(norm_max,op=dist.ReduceOp.MAX)
                    raw_norm=float(norm_max)
                    decision=guard.assess(raw_norm,finite_loss)
                    flag=torch.tensor(int(decision['skip']),device=device)
                    if world>1:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
                    skip=bool(flag)
                    decision['skip']=skip
                    if skip and decision['reason'] is None:decision['reason']='other_rank'
                    if not skip and (not finite_loss or not math.isfinite(raw_norm)):raise ValueError('Nonfinite training loss/gradient')
                lr_used = optimizer.param_groups[0]["lr"]
                if not skip:
                    optimizer.step()
                    if cosine and scheduler.last_epoch < total_updates - 1:
                        scheduler.step()
                    layer_stats=getattr(optimizer,'last_update_stats',None)
                else:optimizer.zero_grad(set_to_none=True)
                if guard is not None:guard.record(raw_norm,skip,layer_stats)
                synchronize(device)
                step+=1;updates+=1;position+=len(selected)
                if finite_loss:
                    pending_sum+=float(total_squared);pending_elements+=elements
                    if objective is not None:
                        pending_region_sse+=batch_sse.cpu().numpy();pending_region_counts+=batch_counts.cpu().numpy()
                if rank==0 and guard is not None and (skip or step%config['log_every']==0 or position==len(order)):
                    print('CR15 stability '+json.dumps(dict(epoch=epoch+1,step=step,**decision,
                        **guard.summary(),update=layer_stats),allow_nan=False),flush=True)
                if rank==0 and (step%config['log_every']==0 or position==len(order)):
                    print(f'CR15 {name} epoch={epoch+1}/{config["epochs"]} batch={math.ceil(position/config["batch_cases"])}/{math.ceil(len(order)/config["batch_cases"])} step={step} cases={position}/{len(order)} batch_cases={len(selected)} loss={float(total_squared)/elements:.7g} lr={lr_used:.4g} rank0_seconds={time.perf_counter()-batch_started:.3f} peak_GiB={capacity()["gpu_peak_GiB"]:.3f}',flush=True)
                if rank==0 and objective is not None and (step%config['log_every']==0 or position==len(order)):
                    print(f'CR15 objective step={step} weighted_loss={float((batch_sse*coefficients).sum()):.7g} region_nodes={batch_counts.tolist()}',flush=True)
                if recovery is not None:
                    if skip and guard.consecutive>=config.get('max_consecutive_skips',10):
                        try:event=recovery.recover(model,optimizer,scheduler,guard,step)
                        except RuntimeError:
                            save(last)
                            raise
                        if rank==0:print('CR15 gradient recovery '+json.dumps(event),flush=True)
                        save(last);status('training')
                    elif not skip:recovery.capture(model,optimizer,guard,step)
                if updates%config['checkpoint_every']==0:save(last);status('training')
            if max_updates is not None and updates>=max_updates:return interrupted('update_budget')
            valid=evaluate(model,norm,prepared,'valid',device,stop=wants_stop,objective=objective)
            if valid is None:return interrupted('signal_or_stop_file')
            value=valid['normalized_mse']
            if not cosine:scheduler.step(value)
            epoch+=1;position=0
            improved=value<best
            if improved:best=value;bad=0
            else:bad+=1
            if not pending_elements:raise ValueError('No finite training losses in completed epoch')
            history.append(dict(epoch=epoch,global_step=step,train_loss=pending_sum/pending_elements,
                val_loss=value,lr=optimizer.param_groups[0]['lr'],validation_rmse=valid['rmse']))
            if track_velocity:
                score=valid['velocity_vector_relative_l2']
                history[-1].update(validation_velocity_vector_relative_l2=score,validation_relative_l2=valid['relative_l2'],validation_vrmse=valid['vrmse'])
                if score<velocity_best:velocity_best=score;save_velocity(score,epoch)
                if rank==0:print(f'CR15 velocity epoch={epoch} val_relative_L2={score:.7g} best={velocity_best:.7g}',flush=True)
            if guard is not None:history[-1]['stability']=guard.summary()
            if objective is not None:
                history[-1]['train_objective']=objective.summary(pending_region_sse,pending_region_counts)
                history[-1]['validation_objective']=valid['training_objective']
                pending_region_sse=np.zeros((5,5));pending_region_counts=np.zeros(5)
            pending_sum=0.;pending_elements=0
            if improved:save(best_path)
            save(last)
            if rank==0:
                atomic_json(history,folder/'history.json')
                print(f'CR15 {name} epoch={epoch}/{config["epochs"]} step={step} train={history[-1]["train_loss"]:.7g} val={value:.7g} lr={optimizer.param_groups[0]["lr"]:.4g} bad={bad}/{config["patience"]}',flush=True)
            if rank==0 and objective is not None:
                print(f'CR15 objective epoch={epoch} train={history[-1]["train_objective"]["objective_loss"]:.7g} val={valid["training_objective"]["objective_loss"]:.7g} regions_val='+str({name:value['normalized_mse'] for name,value in valid['training_objective']['regions'].items()}),flush=True)
            status('training')
            if epoch_budget and epoch-initial_epoch>=epoch_budget:return interrupted('epoch_budget')
        training_seconds=elapsed+time.perf_counter()-started;finalizing=True
        checkpoint=torch.load(best_path,map_location='cpu',weights_only=False);model.load_state_dict(checkpoint['state_dict'])
        if rank==0:print(f'CR15 final evaluation: frozen best epoch={checkpoint["completed_epochs"]}; validation/test/baseline',flush=True)
        metrics={}
        for split in ['valid','test','baseline']:
            if not len(stores[split]):continue
            result=evaluate(model,norm,prepared,split,device,folder/'predictions'/split,stop=wants_stop,objective=objective)
            if result is None:return interrupted('signal_or_stop_file')
            metrics['validation' if split=='valid' else split]=result
        stats=gather(capacity())
        report=dict(state='complete',model=name,dataset='CR15',completed_epochs=epoch,
            optimizer_steps=guard.applied if guard is not None else step,best_epoch=checkpoint['completed_epochs'],fields=FIELDS,units=UNITS,config=config,
            training_seconds=training_seconds,early_stopped=bad>=config['patience'],capacity=stats,
            cache_identity=prepared['identity'],selection='Minimum validation normalized MSE; test/baseline only after selection',
            label_quality=prepared['contract']['label_quality'],near_wall_metrics_available=False,**metrics)
        if guard is not None:report['stability']=guard.summary()
        if recovery is not None:report['gradient_recoveries']=recovery.events
        if rank==0:
            atomic_json(report,folder/'report.json')
            print(f'CR15 complete: test normalized MSE={report["test"]["normalized_mse"]:.7g}; test RMSE={report["test"]["rmse"]}; capacity={stats}',flush=True)
        if track_velocity:
            selected=torch.load(velocity_path,map_location='cpu',weights_only=False);model.load_state_dict(selected['state_dict'])
            speed_metrics={}
            for split in ['valid','test','baseline']:
                if not len(stores[split]):continue
                result=evaluate(model,norm,prepared,split,device,folder/'predictions_velocity'/split,stop=wants_stop,objective=objective)
                if result is None:return interrupted('signal_or_stop_file')
                speed_metrics['validation' if split=='valid' else split]=result
            if rank==0:
                atomic_json(dict(model=name,dataset='CR15',state='complete',completed_epochs=epoch,best_epoch=selected['completed_epochs'],
                    config=config,cache_identity=prepared['identity'],fields=FIELDS,units=UNITS,
                    selection='Minimum validation pooled velocity-vector relative L2 among available checkpoints; test only after selection',
                    **speed_metrics),folder/'report_velocity.json')
                print(f'CR15 velocity complete: best_epoch={selected["completed_epochs"]} test_relative_L2={speed_metrics["test"]["velocity_vector_relative_l2"]:.7g}; fields_relative_L2={speed_metrics["test"]["relative_l2"]}; fields_VRMSE={speed_metrics["test"]["vrmse"]}',flush=True)
        status('complete',best_epoch=checkpoint['completed_epochs'],capacity=stats);barrier();return report
    except Exception as error:
        status('failed',error=str(error));raise
    finally:
        for number,old in previous.items():signal.signal(number,old)
