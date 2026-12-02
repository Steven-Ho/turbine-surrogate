"""Geometry-only point-role cache and globally normalized CR15 objectives."""
from collections import OrderedDict
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
from scripts.cr15_point_roles import ROLES,partition_ids

DEFAULT_REGION_WEIGHTS=[1.,.1,.1,.1,.01]
DEFAULT_FIELD_WEIGHTS=[1.,1.,1.,1.,1.]


class PointRoleCache:
    def __init__(self,prepared):
        self.root=Path(os.environ.get('CR15_POINT_ROLE_CACHE_DIR','runs/cr15_point_role_cache_v1'))/prepared['identity']
        self.root.mkdir(parents=True,exist_ok=True);self.arrays=OrderedDict();self.count_cache={}
        self.expected={str(Path(p).resolve()):n for split in prepared['paths'] for p,n in zip(prepared['paths'][split],prepared['nodes'][split])}
    def get(self,path):
        path=str(Path(path).resolve())
        if path in self.arrays:self.arrays.move_to_end(path);return self.arrays[path]
        if path not in self.expected:raise ValueError('Point-role source not registered in prepared split')
        file=self.root/(hashlib.sha256(path.encode()).hexdigest()+'.npz')
        with file.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if file.is_file():
                with np.load(file,allow_pickle=False) as data:roles=data['roles'];counts=data['counts']
            else:
                # Deliberately never read targets or solved diagnostic columns.
                with np.load(path,allow_pickle=False) as data:
                    roles=partition_ids(data['block_shapes'],data['block_offsets'],data['grid_integer_flags'],data['grid_flags_present'],data['original_node_ids'])
                counts=np.bincount(roles,minlength=len(ROLES)).astype(np.int64)
                with tempfile.NamedTemporaryFile(dir=self.root,suffix='.npz',delete=False) as stream:
                    temporary=Path(stream.name);np.savez(stream,roles=roles,counts=counts)
                temporary.replace(file)
        if roles.shape!=(self.expected[path],) or roles.dtype!=np.uint8 or np.any(roles>=len(ROLES)) or not np.array_equal(np.bincount(roles,minlength=5),counts):raise ValueError('Invalid point-role cache')
        self.count_cache[path]=counts;self.arrays[path]=roles
        while len(self.arrays)>2:self.arrays.popitem(last=False)
        return roles
    def counts(self,path):
        path=str(Path(path).resolve())
        if path not in self.count_cache:self.get(path)
        return self.count_cache[path]


def region_sse(prediction,target,roles):
    if prediction.shape!=target.shape or prediction.shape!=(len(roles),5):raise ValueError('Expected five normalized output channels')
    # Five ordinary reductions avoid atomic contention into only 25 bins.
    error=(prediction-target).square()
    return torch.stack([(error*(roles==i)[:,None]).sum(0) for i in range(5)])


class RegionObjective:
    def __init__(self,config):
        self.mode=config.get('loss_mode','node');self.regions=np.asarray(config.get('region_weights',DEFAULT_REGION_WEIGHTS),dtype=float)
        self.fields=np.asarray(config.get('field_weights',DEFAULT_FIELD_WEIGHTS),dtype=float)
        for value in [self.regions,self.fields]:
            if value.shape!=(5,) or not np.isfinite(value).all() or (value<0).any() or not value.sum()>0:raise ValueError('Weights must be finite, nonnegative five-vectors with positive sums')
        if self.mode not in ['node','regional']:raise ValueError('Invalid loss mode')
    def coefficients(self,counts):
        fields=torch.as_tensor(self.fields,device=counts.device,dtype=torch.float64);fields=fields/fields.sum()
        if self.mode=='node':
            if counts.sum()<=0:raise ValueError('Empty global batch')
            return fields[None,:].expand(5,-1)/counts.sum()
        weights=torch.as_tensor(self.regions,device=counts.device,dtype=torch.float64)*(counts>0)
        if weights.sum()<=0:raise ValueError('No nonempty positively weighted region in global batch')
        return (weights/weights.sum()/counts.clamp_min(1))[:,None]*fields[None,:]
    def value(self,sse,counts):return (sse*self.coefficients(counts)).sum()
    def summary(self,sse,counts):
        sse=torch.as_tensor(sse,dtype=torch.float64);counts=torch.as_tensor(counts,dtype=torch.float64)
        return dict(objective_loss=float(self.value(sse,counts)),regions={name:dict(nodes=int(counts[i]),
            normalized_mse=float(sse[i].sum()/(counts[i]*5)) if counts[i]>0 else None,
            field_normalized_mse=(sse[i]/counts[i]).tolist() if counts[i]>0 else [None]*5) for i,name in enumerate(ROLES)})
