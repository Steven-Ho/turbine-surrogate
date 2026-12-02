"""Target-independent CR15 logical output roles, shared by training and evaluation."""
import numpy as np

ROLES=['cell_center','face_flag3_candidate_wall','other_flagged_face','unknown_face','edge_corner_output']

def classify(shapes,flags,present):
 roles=[]
 for shape,flag,known in zip(shapes,flags,present):
  ni,nj,nk=map(int,shape);n=ni*nj*nk
  if min(ni,nj,nk)<3 or len(flag)!=n or len(known)!=n:raise ValueError('Bad block dimensions/flags')
  ids=np.arange(n);i=ids%ni;j=ids//ni%nj;k=ids//(ni*nj)
  faces=((i==0)|(i==ni-1)).astype(np.int8)+((j==0)|(j==nj-1))+((k==0)|(k==nk-1))
  role=np.full(n,4,dtype=np.uint8);role[faces==0]=0
  role[(faces==1)&known&(flag==3)]=1
  role[(faces==1)&known&(flag!=3)]=2
  role[(faces==1)&~known]=3
  roles.append(role)
 return roles


def partition_ids(shapes,offsets,flags,present,original_ids):
    shapes=np.asarray(shapes);offsets=np.asarray(offsets);n=len(original_ids)
    if shapes.ndim!=2 or shapes.shape[1]!=3 or offsets.dtype.kind not in 'iu' or shapes.dtype.kind not in 'iu':raise ValueError('Invalid structured block metadata')
    if not np.array_equal(offsets,np.r_[0,np.cumsum(np.prod(shapes,axis=1))]) or int(offsets[-1])!=n:raise ValueError('Block offsets must cover every original output point')
    if original_ids.dtype.kind not in 'iu' or len(np.unique(original_ids))!=n or original_ids.min()!=0 or original_ids.max()!=n-1:raise ValueError('Original IDs must be a permutation of full structured output IDs')
    if flags.shape!=(n,) or present.shape!=(n,) or present.dtype.kind!='b':raise ValueError('Invalid grid flag or presence arrays')
    # Flags/targets may be stored in a permuted row order; classify canonical IDs.
    canonical_flags=np.empty_like(flags);canonical_present=np.empty_like(present)
    canonical_flags[original_ids]=flags;canonical_present[original_ids]=present
    chunks=classify(shapes,[canonical_flags[lo:hi] for lo,hi in zip(offsets[:-1],offsets[1:])],
                          [canonical_present[lo:hi] for lo,hi in zip(offsets[:-1],offsets[1:])])
    role=np.concatenate(chunks)[original_ids]
    if role.shape!=(n,) or not np.all((role>=0)&(role<len(ROLES))):raise ValueError('Invalid/disjoint point-role coverage')
    return role

