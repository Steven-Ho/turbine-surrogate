"""CPU-only full-node CR15 relative-L2 evaluation and five-field error plots.

No training, raw MAP scan, checkpoint loading, Torch, VTK or GPU dependency.
Metrics stream all saved cases; plots use bounded node subsets only.
"""
import argparse
import csv
from datetime import datetime
import html
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
import summarize_fann_run as visual

FIELDS=['VelocityX','VelocityY','VelocityZ','Pressure','Temperature']
UNITS=['m/s','m/s','m/s','Pa','K']


def relative(error_squared,truth_squared):
    # A zero reference norm has no defined relative error; never hide it with eps.
    return float(np.sqrt(error_squared/truth_squared)) if truth_squared>0 else None


def case_statistics(truth,prediction,chunk=65536):
    if truth.shape!=prediction.shape or truth.ndim!=2 or truth.shape[1]!=5 or not len(truth):raise ValueError('Expected aligned, nonempty N x 5 fields')
    sse=np.zeros(5);absolute=np.zeros(5);total=np.zeros(5);squares=np.zeros(5)
    for begin in range(0,len(truth),chunk):
        a=truth[begin:begin+chunk].astype(np.float64);b=prediction[begin:begin+chunk].astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite truth/prediction')
        error=b-a;sse+=(error**2).sum(0);absolute+=np.abs(error).sum(0);total+=a.sum(0);squares+=(a**2).sum(0)
    return dict(nodes=len(truth),sse=sse,absolute=absolute,total=total,truth_squared=squares)


def metrics(stats):
    n=stats['nodes'];sse=stats['sse'];squares=stats['truth_squared'];denominator=squares-stats['total']**2/n
    return dict(rmse=np.sqrt(sse/n).tolist(),mae=(stats['absolute']/n).tolist(),
                r2=[float(1-a/b) if b>0 else None for a,b in zip(sse,denominator)],
                relative_l2=[relative(a,b) for a,b in zip(sse,squares)],
                velocity_vector_relative_l2=relative(sse[:3].sum(),squares[:3].sum()))


def mean_defined(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def discover(root):
    if root is not None:
        root=Path(root).expanduser().resolve()
        if (root/'GeoTransolver/report.json').is_file():root=root/'GeoTransolver'
        return root
    candidates=[]
    for path in sorted(Path('runs').glob('cr15_geo_base_lr1e3_2nodes_800_*/GeoTransolver/report.json')):
        r=json.loads(path.read_text())
        if r.get('state')=='complete' and r.get('dataset')=='CR15':candidates.append(path.parent.resolve())
    if len(candidates)!=1:raise ValueError('Specify --run-root: need exactly one completed LR1e-3 CR15 experiment')
    return candidates[0]


def score_split(report,split,folder,mappings,prepared):
    original=report[split];rows=[];totals=dict(nodes=0,**{k:np.zeros(5) for k in ['sse','absolute','total','truth_squared']})
    names=set()
    for index,row in enumerate(original['samples']):
        name=row.get('sample',Path(row['source']).stem)
        if name in names:raise ValueError('Duplicate sample in split: '+name)
        names.add(name)
        source=(prepared/'samples'/Path(row['source']).name if prepared is not None else visual.locate(row['source'],folder,mappings))
        prediction=visual.locate(row['prediction_file'],folder,mappings,prediction=True)
        print(f'{datetime.now().astimezone().isoformat(timespec="seconds")} {split} case={index+1}/{len(original["samples"])} sample={name}',flush=True)
        with np.load(source,allow_pickle=False) as data:
            truth=data['targets'];ids=data['original_node_ids'];fields=data['output_names'].tolist()
        with np.load(prediction,allow_pickle=False) as data:
            predicted=data['prediction'];prediction_ids=data['original_node_ids'];output_names=data['output_names'].tolist()
            if 'source' in data and Path(str(data['source'])).name!=Path(row['source']).name:raise ValueError('Prediction source case differs')
        if fields!=FIELDS or output_names!=FIELDS:raise ValueError('Wrong five-field ordering')
        if not np.array_equal(ids,prediction_ids) or len(ids)!=len(truth) or len(np.unique(ids))!=len(ids):raise ValueError('Original node IDs differ or are not unique')
        stats=case_statistics(truth,predicted);metric=metrics(stats)
        if stats['nodes']!=row['nodes']:raise ValueError('Saved report node count differs')
        np.testing.assert_allclose(metric['rmse'],row['rmse'],rtol=1e-5,atol=1e-6,err_msg='Predictions differ from report RMSE')
        rows.append(dict(sample=name,source=str(source.resolve()),prediction_file=str(prediction.resolve()),nodes=stats['nodes'],**metric))
        for key in totals:totals[key]+=stats[key]
        del truth,predicted
    if totals['nodes']!=original['nodes'] or len(rows)!=original['cases']:raise ValueError('Saved split membership/count differs')
    aggregate=metrics(totals)
    np.testing.assert_allclose(aggregate['rmse'],original['rmse'],rtol=1e-5,atol=1e-6)
    np.testing.assert_allclose(aggregate['mae'],original['mae'],rtol=1e-5,atol=1e-6)
    mean_l2=[mean_defined([row['relative_l2'][j] for row in rows]) for j in range(5)]
    result=dict(cases=len(rows),nodes=totals['nodes'],fields=FIELDS,units=UNITS,**aggregate,
        pooled_relative_l2=aggregate['relative_l2'],mean_case_relative_l2=mean_l2,
        undefined_case_relative_l2_counts=[sum(row['relative_l2'][j] is None for row in rows) for j in range(5)],
        pooled_velocity_vector_relative_l2=aggregate['velocity_vector_relative_l2'],
        mean_case_velocity_vector_relative_l2=mean_defined([row['velocity_vector_relative_l2'] for row in rows]),
        undefined_case_velocity_vector_relative_l2_count=sum(row['velocity_vector_relative_l2'] is None for row in rows),samples=rows)
    return result


def csv_rows(results):
    global_rows=[];case_rows=[]
    for split,result in results.items():
        for j,field in enumerate(FIELDS):
            global_rows.append(dict(split=split,field=field,unit=UNITS[j],nodes=result['nodes'],cases=result['cases'],
                rmse=result['rmse'][j],mae=result['mae'][j],r2=result['r2'][j],
                mean_case_relative_l2_percent=100*result['mean_case_relative_l2'][j] if result['mean_case_relative_l2'][j] is not None else None,
                pooled_relative_l2_percent=100*result['pooled_relative_l2'][j] if result['pooled_relative_l2'][j] is not None else None,
                undefined_cases=result['undefined_case_relative_l2_counts'][j]))
        for row in result['samples']:
            for j,field in enumerate(FIELDS):
                case_rows.append(dict(split=split,sample=row['sample'],nodes=row['nodes'],field=field,rmse=row['rmse'][j],mae=row['mae'][j],r2=row['r2'][j],
                    relative_l2_percent=100*row['relative_l2'][j] if row['relative_l2'][j] is not None else None,
                    velocity_vector_relative_l2_percent=100*row['velocity_vector_relative_l2'] if row['velocity_vector_relative_l2'] is not None else None))
    return global_rows,case_rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--prepared',type=Path,help='Override prepared directory if saved source paths moved')
    p.add_argument('--splits',nargs='+',choices=['validation','test','baseline'],default=['validation','test','baseline'])
    p.add_argument('--plot-split',choices=['validation','test','baseline'],default='test')
    p.add_argument('--cases',type=int,default=3);p.add_argument('--max-points',type=int,default=30000);p.add_argument('--slice-points',type=int,default=15000)
    p.add_argument('--slice-axis',choices=['x','y','z'],default='z');p.add_argument('--slice-fractions',nargs='+',type=float,default=[.25,.5,.75])
    p.add_argument('--slice-width',type=float,default=.01);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--path-map',action='append',default=[],metavar='OLD=NEW')
    args=p.parse_args()
    if min(args.cases,args.max_points,args.slice_points)<1 or not 0<args.slice_width<=1 or any(not 0<=v<=1 for v in args.slice_fractions):p.error('Invalid plot counts/slab parameters')
    if len(set(args.splits))!=len(args.splits) or args.plot_split not in args.splits:p.error('Splits must be distinct and include plot-split')
    mappings=[]
    for value in args.path_map:
        if '=' not in value:p.error('path-map must be OLD=NEW')
        mappings.append(value.split('=',1))
    folder=discover(args.run_root);report=json.loads((folder/'report.json').read_text())
    if report.get('state')!='complete' or report.get('dataset')!='CR15' or report.get('fields')!=FIELDS:raise ValueError('Expected completed CR15 five-field report')
    output=(args.output or folder/f'cr15_evaluation_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    archive=output.with_name(output.name+'.zip')
    if output.exists() or archive.exists():raise FileExistsError('Output or ZIP already exists: '+str(output))
    output.mkdir(parents=True)
    prepared=args.prepared.expanduser().resolve() if args.prepared else None
    results={split:score_split(report,split,folder,mappings,prepared) for split in args.splits if split in report}
    if args.plot_split not in results:raise ValueError('Missing requested plot split')
    fields,cases=csv_rows(results);visual.write_csv(output/'field_metrics.csv',fields);visual.write_csv(output/'case_metrics.csv',cases)
    vector_rows=[dict(split=s,mean_case_relative_l2_percent=100*r['mean_case_velocity_vector_relative_l2'] if r['mean_case_velocity_vector_relative_l2'] is not None else None,
        pooled_relative_l2_percent=100*r['pooled_velocity_vector_relative_l2'] if r['pooled_velocity_vector_relative_l2'] is not None else None,
        undefined_cases=r['undefined_case_velocity_vector_relative_l2_count']) for s,r in results.items()]
    visual.write_csv(output/'velocity_vector_metrics.csv',vector_rows)
    visual.FIELDS=FIELDS;visual.UNITS=UNITS
    history=json.loads((folder/'history.json').read_text()) if (folder/'history.json').is_file() else []
    images=visual.training_plots(history,output)
    selected=visual.representatives(results[args.plot_split]['samples'],results[args.plot_split]['rmse'],args.cases)
    plots=[]
    for index,(score,row) in enumerate(selected):
        for plane,fraction in enumerate(args.slice_fractions):
            subfolder=output/f'case_{index:02d}_slice_{plane:02d}';subfolder.mkdir()
            plot_args=SimpleNamespace(**vars(args));plot_args.slice_fraction=fraction;plot_args.fields=FIELDS
            plot=visual.visualize_case(row,score,folder,subfolder,index,plot_args,mappings)
            plot['sample']=row['sample'];plot['slice_fraction']=fraction
            plot['images']=[str(Path(subfolder.name)/image) for image in plot['images']];plots.append(plot)
    notes=[
        'Metrics use every original node of every listed case; all RMSE/MAE were recomputed and checked against report.json.',
        'relative L2 = sqrt(sum((prediction-truth)^2)/sum(truth^2)); JSON values are fractions, CSV/HTML values are percentages.',
        'Mean-case relative L2 weights each case equally. Pooled relative L2 combines squared errors and reference norms before taking the square root.',
        'Velocity-vector relative L2 combines u,v,w squared errors and reference norms; it is not speed-magnitude relative error.',
        'Zero reference norm produces null, not an epsilon-divided percentage. Undefined case counts are reported.',
        'Plots show sampled original nodes in geometric slabs, with no interpolation across holes. Metrics never use plot subsamples.',
        'Truth/prediction share 1st–99th percentile color limits; signed errors use symmetric 99th-percentile limits, so extreme values may saturate.',
        'Representative cases span low/median/high normalized RMSE scores, not field-specific worst cases.',
        'Baseline entries may be duplicate reference solutions; they are reported separately from validation/test.',
        'No raw-data audit, dataset-wide fingerprint or new training is performed. Only necessary prediction/truth alignment and metric consistency checks are made.'
    ]
    summary=dict(model=report['model'],dataset='CR15',best_epoch=report['best_epoch'],completed_epochs=report['completed_epochs'],
        run_root=str(folder),cache_identity=report.get('cache_identity'),label_quality=report.get('label_quality'),
        fields=FIELDS,units=UNITS,results=results,plots=plots,notes=notes)
    visual.json_write(output/'summary.json',summary);visual.json_write(output/'original_report.json',report)
    esc=html.escape;fmt=lambda v:'undefined' if v is None else f'{v:.6g}'
    doc='<!doctype html><meta charset="utf-8"><title>CR15 prediction evaluation</title><style>body{max-width:1400px;margin:30px auto;font:15px sans-serif}img{max-width:100%}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:right}</style>'
    doc+=f'<h1>CR15 · {esc(report["model"])} · best epoch {report["best_epoch"]}</h1><p>Five-field full-node evaluation. Percentages below are relative L2, not MAPE.</p>'
    doc+='<table><tr>'+''.join(f'<th>{label}</th>' for label in ['Split','Field','Unit','RMSE','MAE','R²','Mean-case L2 %','Pooled L2 %'])+'</tr>'
    for row in fields:
        doc+='<tr>'+''.join(f'<td>{esc(str(row[k]) if k in ["split","field","unit"] else fmt(row[k]))}</td>' for k in ['split','field','unit','rmse','mae','r2','mean_case_relative_l2_percent','pooled_relative_l2_percent'])+'</tr>'
    doc+='</table><h2>Velocity vector relative L2</h2>'
    for row in vector_rows:doc+=f'<p>{esc(row["split"])}: mean-case {fmt(row["mean_case_relative_l2_percent"])}%; pooled {fmt(row["pooled_relative_l2_percent"])}%.</p>'
    for image in images:doc+=f'<img src="{image}" alt="{image}">'
    for plot in plots:
        doc+=f'<h2>{esc(plot["sample"])} · {args.slice_axis} fraction {plot["slice_fraction"]}</h2>'
        for image in plot['images']:doc+=f'<img loading="lazy" src="{image}" alt="{image}">'
    doc+='<h2>Definitions and limits</h2><ul>'+''.join(f'<li>{esc(note)}</li>' for note in notes)+'</ul>'
    (output/'index.html').write_text(doc)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(output.rglob('*')):
            if path.is_file():zipped.write(path,arcname=str(Path(output.name)/path.relative_to(output)))
    for row in fields:
        if row['split']=='test':print(f'{row["field"]}: mean-case relative L2={fmt(row["mean_case_relative_l2_percent"])}%; pooled={fmt(row["pooled_relative_l2_percent"])}%',flush=True)
    print(f'Done: {output}/index.html\nDownload: {archive} ({archive.stat().st_size/1024**2:.1f} MiB)',flush=True)

if __name__=='__main__':main()
