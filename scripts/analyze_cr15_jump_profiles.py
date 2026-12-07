"""Multi-field grid-line jump alignment and resolved gradient-width diagnostics."""
import argparse,csv,io,zipfile,json
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def peak(s,y,valid):
 ds=np.diff(s);delta=np.linalg.norm(np.diff(y,axis=0),axis=1) if y.ndim==2 else np.abs(np.diff(y))
 g=np.divide(delta,ds,out=np.zeros_like(delta),where=ds>1e-12);indices=np.flatnonzero(valid&(ds>1e-12))
 if not len(indices):return None
 j=int(indices[np.argmax(g[indices])]);left=right=j
 while left>0 and valid[left-1] and g[left-1]>=g[j]/2:left-=1
 while right<len(g)-1 and valid[right+1] and g[right+1]>=g[j]/2:right+=1
 return dict(index=j,arc=float((s[j]+s[j+1])/2),width=float(s[right+1]-s[left]),edge_jump=float(delta[j]),gradient=float(g[j]))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit-zip',type=Path,required=True);p.add_argument('--output',type=Path);args=p.parse_args()
 out=(args.output or Path('runs')/f'cr15_jump_profiles_{datetime.now():%Y%m%d_%H%M%S}').resolve();out.mkdir(parents=True,exist_ok=False);rows=[]
 with zipfile.ZipFile(args.audit_zip) as z:
  for name in z.namelist():
   if not name.endswith('/profiles.csv'):continue
   original=list(csv.DictReader(io.StringIO(z.read(name).decode())));line=[r for r in original if r['block']=='0' and r['axis']=='i']
   if not line:continue
   sample=line[0]['sample'];s=np.array([float(r['arc_m']) for r in line]);x=np.array([float(r['x']) for r in line]);valid=(x[:-1]+x[1:]>=.89)&(x[:-1]+x[1:]<=.92)
   truth={f:np.array([float(r['truth_'+f]) for r in line]) for f in ['u','v','w','p','T']};has=bool(line[0]['pred_u']);pred={f:np.array([float(r['pred_'+f]) for r in line]) for f in truth} if has else {}
   vector=np.column_stack([truth[f] for f in ['u','v','w']]);ref=peak(s,vector,valid)
   if ref is None:continue
   midpoint=(s[:-1]+s[1:])/2;local=valid&(np.abs(midpoint-ref['arc'])<=.003)
   fig,axes=plt.subplots(2,3,figsize=(14,7),constrained_layout=True) if has else (None,None)
   for index,f in enumerate(['velocity_vector','u','v','w','p','T']):
    y=vector if f=='velocity_vector' else truth[f];yh=np.column_stack([pred[c] for c in ['u','v','w']]) if f=='velocity_vector' and has else pred.get(f)
    t=peak(s,y,local);q=peak(s,yh,local) if has else None
    if t is None:continue
    j=t['index'];r=dict(sample=sample,split=Path(name).parts[-3],field=f,truth_peak_x=float((x[j]+x[j+1])/2),truth_peak_arc=t['arc'],truth_width_m=t['width'],truth_edge_jump=t['edge_jump'],truth_gradient=t['gradient'],pred_shift_m=q['arc']-t['arc'] if q else None,pred_width_m=q['width'] if q else None,pred_edge_jump=q['edge_jump'] if q else None,pred_gradient=q['gradient'] if q else None,edge_role_a=line[j].get('role'),edge_role_b=line[j+1].get('role'))
    rows.append(r)
    if has:
     ax=axes.flat[index];display=np.linalg.norm(y,axis=1) if y.ndim==2 else y;show=np.linalg.norm(yh,axis=1) if yh.ndim==2 else yh
     ax.plot((s-t['arc'])*1000,display,label='truth');ax.plot((s-t['arc'])*1000,show,label='prediction');ax.axvline((q['arc']-t['arc'])*1000,color='gray',ls=':');ax.set(xlim=(-4,4),xlabel='Arclength relative to truth peak (mm)',title=f);ax.legend(fontsize=8);ax.grid(alpha=.2)
   if fig is not None:fig.savefig(out/(sample+'_aligned.png'),dpi=150);plt.close(fig)
 with (out/'jump_metrics.csv').open('w',newline='') as stream:w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
 for ax,f in zip(axes,['velocity_vector','p','T']):
  rr=[r for r in rows if r['field']==f];ax.hist([r['truth_peak_x'] for r in rr],bins=25);ax.set(title=f,xlabel='Truth peak x (m)',ylabel='Case count')
 fig.savefig(out/'truth_peak_positions.png',dpi=160);plt.close(fig)
 (out/'README.txt').write_text('Profiles are block0/i lines selected in the prior audit, not a common physical streamline across cases. Alignment is by each field peak within +/-3mm arclength of the local velocity-vector peak. Prediction search uses this same local window. Width is contiguous half-maximum gradient support, lower-bounded by grid spacing; multiple peaks and boundary-role transitions require manual review. No physical shock/contact classification. Pressure in Pa, temperature K; velocity vector peak uses vector differences, while its plot shows speed magnitude.\n')
 with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for f in out.iterdir():z.write(f,out.name+'/'+f.name)
 print(out.with_suffix('.zip'))
if __name__=='__main__':main()
