"""Optional accepted-gradient anomaly guard and module-wise Adam update clipping."""
from collections import deque
import copy
import math
import numpy as np
import torch

STABILITY_KEYS=['stability_logging','adaptive_grad_skip','grad_window','grad_warmup','grad_multiplier',
                'grad_mad_factor','max_consecutive_skips','update_clip','update_param_floor']


RECOVERY_KEYS=['grad_recovery','recovery_factor','recovery_limit','recovery_interval']


class GradientGuard:
    def __init__(self,config):
        self.config=config
        self.window=deque(maxlen=config.get('grad_window',100))
        self.attempted=self.applied=self.skipped=self.consecutive=0
        self.grad_clipped=self.layer_clipped=self.layers_seen=0
    def assess(self,norm,finite_loss=True):
        threshold=None
        if len(self.window)>=self.config.get('grad_warmup',20):
            values=np.asarray(self.window);median=float(np.median(values))
            mad=float(np.median(np.abs(values-median)))
            threshold=max(self.config.get('grad_multiplier',5.)*median,
                          median+self.config.get('grad_mad_factor',6.)*1.4826*mad,1e-12)
        anomalous=not finite_loss or not math.isfinite(norm) or (threshold is not None and norm>threshold)
        skip=self.config.get('adaptive_grad_skip',False) and anomalous
        return dict(grad_norm=norm if math.isfinite(norm) else None,threshold=threshold,skip=bool(skip),
                    reason='nonfinite' if not finite_loss or not math.isfinite(norm) else 'adaptive_norm' if skip else None)
    def record(self,norm,skip,layer_stats=None):
        self.attempted+=1
        if skip:
            self.skipped+=1;self.consecutive+=1
            if self.consecutive>=self.config.get('max_consecutive_skips',10) and not self.config.get('grad_recovery',False):
                raise RuntimeError('Consecutive skipped steps reached safety limit; inspect data/gradients instead of silently skipping training')
        else:
            self.applied+=1;self.consecutive=0;self.window.append(float(norm))
            self.grad_clipped+=int(norm>self.config['grad_clip'])
            if layer_stats:
                self.layer_clipped+=layer_stats['clipped_layers'];self.layers_seen+=layer_stats['layers']
    def summary(self):
        return dict(attempted_steps=self.attempted,applied_steps=self.applied,skipped_steps=self.skipped,
                    consecutive_skips=self.consecutive,gradient_clipped_steps=self.grad_clipped,
                    update_clipped_layers=self.layer_clipped,update_layers_seen=self.layers_seen)
    def state_dict(self):return dict(window=list(self.window),**self.summary())
    def load_state_dict(self,state):
        self.window.extend(state['window'])
        for attr,key in [('attempted','attempted_steps'),('applied','applied_steps'),('skipped','skipped_steps'),
                         ('consecutive','consecutive_skips'),('grad_clipped','gradient_clipped_steps'),
                         ('layer_clipped','update_clipped_layers'),('layers_seen','update_layers_seen')]:setattr(self,attr,state[key])


class LayerClippedAdam(torch.optim.Adam):
    """Clip actual Adam deltas, jointly for a module's direct weight/bias tensors.

    Adam moments/step advance normally; only parameter displacement is limited.
    Relative L2 cap is ratio * max(previous parameter norm, floor * sqrt(numel)).
    """
    def __init__(self,named_parameters,ratio=.01,param_floor=.001,**kwargs):
        named=list(named_parameters);super().__init__([p for _,p in named],**kwargs)
        self.ratio=ratio;self.param_floor=param_floor;self.layer_groups={};self.last_update_stats={}
        for name,param in named:self.layer_groups.setdefault(name.rsplit('.',1)[0] if '.' in name else '<root>',[]).append(param)
    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:raise ValueError('Closure is unsupported for layer update clipping')
        previous={p:p.detach().clone() for group in self.layer_groups.values() for p in group if p.grad is not None}
        result=super().step();clipped=layers=0;minimum=1.;largest=0.;largest_after=0.
        for group in self.layer_groups.values():
            active=[p for p in group if p in previous]
            if not active:continue
            old_norm=torch.stack([previous[p].float().norm() for p in active]).norm()
            deltas=[p-previous[p] for p in active]
            update_norm=torch.stack([delta.float().norm() for delta in deltas]).norm()
            denominator=old_norm.clamp_min(self.param_floor*math.sqrt(sum(p.numel() for p in active)))
            relative=float(update_norm/denominator)
            if not math.isfinite(relative):raise ValueError('Nonfinite Adam update; no checkpoint of this update will be saved')
            scale=min(1.,self.ratio/max(relative,1e-30));layers+=1;largest=max(largest,relative)
            largest_after=max(largest_after,relative*scale)
            if scale<1:
                clipped+=1;minimum=min(minimum,scale)
                for p,delta in zip(active,deltas):p.copy_(previous[p]+delta*scale)
        self.last_update_stats=dict(layers=layers,clipped_layers=clipped,min_scale=minimum,
                                    max_relative_update=largest,max_applied_relative_update=largest_after)
        return result


def cpu_copy(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


class RecoveryBuffer:
    """Two lagged CPU snapshots; freeze immediately on the first rejected batch."""
    def __init__(self,config,state=None):
        self.config=config;self.snapshots=[];self.events=[]
        if state is not None:
            self.snapshots=state['snapshots'];self.events=state['events']
    def capture(self,model,optimizer,guard,step,force=False):
        if guard.consecutive or (not force and guard.applied%self.config.get('recovery_interval',10)):return
        self.snapshots.append(dict(model=cpu_copy(model.state_dict()),optimizer=cpu_copy(optimizer.state_dict()),
                                   window=list(guard.window),step=step))
        self.snapshots=self.snapshots[-2:]
    def recover(self,model,optimizer,scheduler,guard,step):
        if len(self.events)>=self.config.get('recovery_limit',3):raise RuntimeError('Gradient recovery budget exhausted')
        anchor=self.snapshots[0]
        current=[g['lr'] for g in optimizer.param_groups]
        minimum=self.config['min_lr'];factor=self.config.get('recovery_factor',.5)
        rates=[max(minimum,min(lr,g['lr'])*factor) for lr,g in zip(current,anchor['optimizer']['param_groups'])]
        if not any(new<old for new,old in zip(rates,current)):raise RuntimeError('Cannot lower LR further during gradient recovery')
        model.load_state_dict(anchor['model'],strict=True);optimizer.load_state_dict(copy.deepcopy(anchor['optimizer']))
        optimizer.zero_grad(set_to_none=True)
        for group,lr in zip(optimizer.param_groups,rates):group['lr']=lr
        # Keep the validation timeline/best; restart Plateau patience at the lower LR.
        scheduler._last_lr=rates;scheduler.num_bad_epochs=0;scheduler.cooldown_counter=self.config['lr_cooldown']
        guard.window.clear();guard.window.extend(anchor['window']);guard.consecutive=0
        event=dict(step=step,anchor_step=anchor['step'],old_lrs=current,new_lrs=rates,recovery=len(self.events)+1)
        self.events.append(event)
        # Replace both anchors: another failed recovery must lower the current LR again.
        self.snapshots=[];self.capture(model,optimizer,guard,step,force=True)
        return event
    def state_dict(self):return dict(snapshots=self.snapshots,events=self.events)
