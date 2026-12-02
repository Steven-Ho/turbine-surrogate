"""CPU-only region evaluation of existing CR15 full-output predictions.

Partition from structured block indices and grid flags only. Preserve all-point
metrics, report wall candidates explicitly, never edit fields or impose zeros.
"""
import argparse
from datetime import datetime
import html
import json
from pathlib import Path
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analyze_cr15_predictions as base
from diagnose_cr15_boundaries import classify,ROLES
import summarize_fann_run as visual

FIELDS=base.FIELDS;UNITS=base.UNITS
GROUPS=['all_points',*ROLES]


def empty():
    return dict(nodes=0,zero_velocity_nodes=0,**{key:np.zeros(5,dtype=np.float64) for key in ['sse','absolute','total','truth_squared']})


def add(a,b):
    for key in a:a[key]+=b[key]


def summarize(stats):
    if not stats['nodes']:
        return dict(rmse=[None]*5,mae=[None]*5,r2=[None]*5,relative_l2=[None]*5,velocity_vector_relative_l2=None,velocity_error_rms=None)
    result=base.metrics(stats)
    result['velocity_error_rms']=float(np.sqrt(stats['sse'][:3].sum()/stats['nodes']))
    return result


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


def grouped_statistics(truth,prediction,roles,chunk=65536):
    if truth.shape!=prediction.shape or truth.shape!=(len(roles),5) or not len(roles):raise ValueError('Expected full aligned five-field predictions')
    groups={name:empty() for name in GROUPS}
    for begin in range(0,len(roles),chunk):
        a=truth[begin:begin+chunk].astype(np.float64);b=prediction[begin:begin+chunk].astype(np.float64);r=roles[begin:begin+chunk]
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite fields')
        error=b-a;zero=np.all(a[:,:3]==0,axis=1)
        for code,name in enumerate(GROUPS):
            selected=np.ones(len(a),dtype=bool) if code==0 else r==code-1
            if not selected.any():continue
            t=a[selected];e=error[selected];s=groups[name]
            s['nodes']+=int(selected.sum());s['zero_velocity_nodes']+=int(zero[selected].sum())
            s['sse']+=(e**2).sum(0);s['absolute']+=np.abs(e).sum(0);s['total']+=t.sum(0);s['truth_squared']+=(t**2).sum(0)
    combined=empty()
    for name in ROLES:add(combined,groups[name])
    for key in combined:np.testing.assert_allclose(combined[key],groups['all_points'][key],rtol=1e-10,atol=1e-8,err_msg='Partitions must exactly reconstruct all-output statistics')
    return groups


def share(numerator,denominator):return float(numerator/denominator) if denominator>0 else None


def score_split(report,split,folder,mappings,prepared):
    original=report[split];totals={name:empty() for name in GROUPS};cases=[];seen=set()
    for index,row in enumerate(original['samples']):
        sample=row.get('sample',Path(row['source']).stem)
        if sample in seen:raise ValueError('Duplicate sample: '+sample)
        seen.add(sample)
        source=(prepared/'samples'/Path(row['source']).name if prepared else visual.locate(row['source'],folder,mappings))
        path=visual.locate(row['prediction_file'],folder,mappings,prediction=True)
        with np.load(source,allow_pickle=False) as d:
            truth=d['targets'];ids=d['original_node_ids'];fields=d['output_names'].tolist()
            roles=partition_ids(d['block_shapes'],d['block_offsets'],d['grid_integer_flags'],d['grid_flags_present'],ids)
        with np.load(path,allow_pickle=False) as d:
            predicted=d['prediction'];pred_ids=d['original_node_ids'];pred_fields=d['output_names'].tolist()
            if 'source' in d and Path(str(d['source'])).name!=Path(row['source']).name:raise ValueError('Prediction source differs')
        if fields!=FIELDS or pred_fields!=FIELDS or not np.array_equal(ids,pred_ids):raise ValueError('Field or original point-ID alignment differs')
        stats=grouped_statistics(truth,predicted,roles);all_metric=summarize(stats['all_points'])
        if stats['all_points']['nodes']!=row['nodes']:raise ValueError('Original report point count differs')
        np.testing.assert_allclose(all_metric['rmse'],row['rmse'],rtol=1e-5,atol=1e-6)
        np.testing.assert_allclose(all_metric['mae'],row['mae'],rtol=1e-5,atol=1e-6)
        entry=dict(sample=sample,source=str(source.resolve()),prediction_file=str(path.resolve()),groups={})
        for name in GROUPS:
            add(totals[name],stats[name]);s=stats[name]
            entry['groups'][name]=dict(nodes=s['nodes'],zero_velocity_nodes=s['zero_velocity_nodes'],**summarize(s))
        cases.append(entry)
        print(f'{datetime.now().astimezone().isoformat(timespec="seconds")} {split} {index+1}/{original["cases"]} {sample}: '+
              ', '.join(f'{name}={stats[name]["nodes"]}' for name in ROLES),flush=True)
    all_stats=totals['all_points']
    if all_stats['nodes']!=original['nodes'] or len(cases)!=original['cases']:raise ValueError('Original split counts differ')
    np.testing.assert_allclose(summarize(all_stats)['rmse'],original['rmse'],rtol=1e-5,atol=1e-6)
    result=dict(cases=len(cases),nodes=all_stats['nodes'],groups={},samples=cases)
    for name in GROUPS:
        s=totals[name];metric=summarize(s);present=[c['groups'][name] for c in cases if c['groups'][name]['nodes']]
        result['groups'][name]=dict(nodes=s['nodes'],cases_present=len(present),empty_cases=len(cases)-len(present),
            zero_velocity_nodes=s['zero_velocity_nodes'],zero_velocity_fraction=share(s['zero_velocity_nodes'],s['nodes']),
            node_fraction=share(s['nodes'],all_stats['nodes']),**metric,
            pooled_relative_l2=metric['relative_l2'],
            mean_case_relative_l2=[base.mean_defined([r['relative_l2'][j] for r in present]) for j in range(5)],
            undefined_relative_l2_cases=[sum(r['relative_l2'][j] is None for r in present) for j in range(5)],
            mean_case_velocity_vector_relative_l2=base.mean_defined([r['velocity_vector_relative_l2'] for r in present]),
            undefined_vector_relative_l2_cases=sum(r['velocity_vector_relative_l2'] is None for r in present),
            field_sse_fraction=[share(a,b) for a,b in zip(s['sse'],all_stats['sse'])],
            velocity_sse_fraction=share(s['sse'][:3].sum(),all_stats['sse'][:3].sum()))
    return result


def pct(value):return 100*value if value is not None else None


def exports(results):
    fields=[];vectors=[];case_rows=[]
    for split,result in results.items():
        for name,r in result['groups'].items():
            for j,field in enumerate(FIELDS):
                fields.append(dict(split=split,region=name,field=field,unit=UNITS[j],nodes=r['nodes'],cases_present=r['cases_present'],
                    node_percent=pct(r['node_fraction']),rmse=r['rmse'][j],mae=r['mae'][j],r2=r['r2'][j],
                    mean_case_relative_l2_percent=pct(r['mean_case_relative_l2'][j]),pooled_relative_l2_percent=pct(r['pooled_relative_l2'][j]),
                    squared_error_percent=pct(r['field_sse_fraction'][j]),undefined_cases=r['undefined_relative_l2_cases'][j]))
            vectors.append(dict(split=split,region=name,nodes=r['nodes'],node_percent=pct(r['node_fraction']),
                vector_error_rms_m_s=r['velocity_error_rms'],mean_case_relative_l2_percent=pct(r['mean_case_velocity_vector_relative_l2']),
                pooled_relative_l2_percent=pct(r['velocity_vector_relative_l2']),velocity_squared_error_percent=pct(r['velocity_sse_fraction']),
                zero_truth_velocity_nodes=r['zero_velocity_nodes'],zero_truth_velocity_percent=pct(r['zero_velocity_fraction']),undefined_cases=r['undefined_vector_relative_l2_cases']))
        for sample in result['samples']:
            for name,r in sample['groups'].items():
                for j,field in enumerate(FIELDS):
                    case_rows.append(dict(split=split,sample=sample['sample'],region=name,nodes=r['nodes'],field=field,
                        rmse=r['rmse'][j],mae=r['mae'][j],r2=r['r2'][j],relative_l2_percent=pct(r['relative_l2'][j]),
                        velocity_vector_relative_l2_percent=pct(r['velocity_vector_relative_l2']),velocity_error_rms_m_s=r['velocity_error_rms']))
    return fields,vectors,case_rows


def plot_budget(results,output):
    split='test' if 'test' in results else next(iter(results));groups=results[split]['groups'];names=ROLES
    labels=['Cell centers','Flag3 face\n(wall candidate)','Other faces','Unknown faces','Edge / corner']
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True);x=np.arange(len(names))
    axes[0].bar(x-.2,[pct(groups[n]['node_fraction']) for n in names],.4,label='Point fraction')
    axes[0].bar(x+.2,[pct(groups[n]['velocity_sse_fraction']) or 0 for n in names],.4,label='Velocity squared-error fraction')
    axes[0].set_xticks(x,labels,fontsize=8);axes[0].set_ylabel('Percent');axes[0].set_title(split+': velocity error budget');axes[0].legend(fontsize=8)
    values=np.array([[pct(groups[n]['field_sse_fraction'][j]) if groups[n]['field_sse_fraction'][j] is not None else np.nan for j in range(5)] for n in names])
    plot=axes[1].imshow(values,vmin=0,vmax=100,cmap='YlOrRd',aspect='auto')
    axes[1].set_xticks(np.arange(5),['u','v','w','p','T']);axes[1].set_yticks(x,labels,fontsize=8);axes[1].set_title('Share of each field squared error (%)')
    for i in range(len(names)):
        for j in range(5):axes[1].text(j,i,f'{values[i,j]:.1f}' if np.isfinite(values[i,j]) else 'undefined',ha='center',va='center',fontsize=8)
    fig.colorbar(plot,ax=axes[1],label='%');fig.savefig(output/'error_budget.png',dpi=170);fig.savefig(output/'error_budget.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path);p.add_argument('--prepared',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--splits',nargs='+',choices=['validation','test','baseline'],default=['validation','test','baseline'])
    p.add_argument('--path-map',action='append',default=[],metavar='OLD=NEW');args=p.parse_args()
    if len(set(args.splits))!=len(args.splits):p.error('Duplicate splits')
    mappings=[]
    for item in args.path_map:
        if '=' not in item:p.error('path-map must be OLD=NEW')
        mappings.append(item.split('=',1))
    folder=base.discover(args.run_root);report=json.loads((folder/'report.json').read_text())
    if report.get('dataset')!='CR15' or report.get('state')!='complete' or report.get('fields')!=FIELDS:raise ValueError('Expected completed five-field CR15 report')
    prepared=args.prepared.expanduser().resolve() if args.prepared else None
    output=(args.output or folder/f'cr15_partition_evaluation_{datetime.now():%Y%m%d_%H%M%S}').resolve();archive=output.with_name(output.name+'.zip')
    if output.exists() or archive.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    results={split:score_split(report,split,folder,mappings,prepared) for split in args.splits if split in report}
    if not results:raise ValueError('No requested split exists')
    field_rows,vector_rows,case_rows=exports(results)
    visual.write_csv(output/'region_field_metrics.csv',field_rows);visual.write_csv(output/'region_velocity_metrics.csv',vector_rows);visual.write_csv(output/'case_region_metrics.csv',case_rows)
    notes=[
        'Full original predictions are evaluated without edits, new training, hard boundary constraints or removal of output points.',
        'Roles depend solely on structured indices, grid flags and their presence masks. Truth velocities are diagnostic counts only, never mask inputs.',
        'Flag3 face interior remains a candidate wall label, pending dataset-wide/native BC verification; flag3 edges/corners stay in their own group.',
        'Other known face flags are not automatically classified as inlet, outlet, periodic or interface. Missing flags remain unknown, including zero-velocity targets.',
        'All point IDs must align; every point belongs to exactly one base region. Region sufficient statistics must reconstruct the original all-point statistics.',
        'Relative L2 denominator is the truth norm within that region; zero norm is undefined/null, not an epsilon percentage. Use wall absolute error and vector-error RMS.',
        'Mean-case relative L2 averages defined ratios over cases with points in the region; empty/undefined case counts are explicit.',
        'Velocity error RMS = sqrt(sum_i (du_i^2+dv_i^2+dw_i^2)/N). Its squared-error shares use common physical velocity units.',
        'Boundary squared-error share is not a projected retraining improvement. Cell-center metrics and original all-point metrics are different evaluation scopes.',
        'Region metrics are point-weighted, not cell-volume/face-area weighted. Interface duplicates and edge/corner outputs are retained.',
        'No raw MAP scan, dataset fingerprint audit, checkpoint loading or preparation-cache changes are performed.'
    ]
    summary=dict(dataset='CR15',model=report['model'],best_epoch=report['best_epoch'],completed_epochs=report['completed_epochs'],
        run_root=str(folder),cache_identity=report.get('cache_identity'),fields=FIELDS,units=UNITS,results=results,notes=notes)
    visual.json_write(output/'summary.json',summary);visual.json_write(output/'original_report.json',report);plot_budget(results,output)
    esc=html.escape;fmt=lambda v:'undefined' if v is None else f'{v:.6g}'
    doc='<!doctype html><meta charset="utf-8"><title>CR15 region evaluation</title><style>body{max-width:1600px;margin:25px auto;font:14px sans-serif}td,th{padding:6px;border-bottom:1px solid #ddd;text-align:right}img{max-width:100%}</style>'
    doc+=f'<h1>CR15 · {esc(report["model"])} · region evaluation · best epoch {report["best_epoch"]}</h1><img src="error_budget.png">'
    for split in results:
        doc+=f'<h2>{esc(split)} · velocity</h2><table><tr>'+''.join(f'<th>{v}</th>' for v in ['Region','Points','Point %','Vector error RMS (m/s)','Mean-case L2 %','Pooled L2 %','Velocity error share %','Zero truth velocity %'])+'</tr>'
        for row in vector_rows:
            if row['split']!=split:continue
            doc+='<tr>'+''.join(f'<td>{esc(str(row[k]) if k=="region" else fmt(row[k]))}</td>' for k in ['region','nodes','node_percent','vector_error_rms_m_s','mean_case_relative_l2_percent','pooled_relative_l2_percent','velocity_squared_error_percent','zero_truth_velocity_percent'])+'</tr>'
        doc+='</table><h3>Five-field metrics</h3><table><tr>'+''.join(f'<th>{v}</th>' for v in ['Region','Field','Unit','RMSE','MAE','R²','Mean-case L2 %','Pooled L2 %','Field error share %'])+'</tr>'
        for row in field_rows:
            if row['split']!=split:continue
            doc+='<tr>'+''.join(f'<td>{esc(str(row[k]) if k in ["region","field","unit"] else fmt(row[k]))}</td>' for k in ['region','field','unit','rmse','mae','r2','mean_case_relative_l2_percent','pooled_relative_l2_percent','squared_error_percent'])+'</tr>'
        doc+='</table>'
    doc+='<h2>Definitions and limits</h2><ul>'+''.join(f'<li>{esc(n)}</li>' for n in notes)+'</ul>'; (output/'index.html').write_text(doc)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.iterdir()):
            if path.is_file():z.write(path,arcname=str(Path(output.name)/path.name))
    selected=results.get('test',next(iter(results.values())))
    for name,r in selected['groups'].items():print(f'{name}: N={r["nodes"]}; vector L2={fmt(pct(r["velocity_vector_relative_l2"]))}%; velocity SSE share={fmt(pct(r["velocity_sse_fraction"]))}%',flush=True)
    print(f'Done: {output}/index.html\nDownload: {archive}',flush=True)

if __name__=='__main__':main()
