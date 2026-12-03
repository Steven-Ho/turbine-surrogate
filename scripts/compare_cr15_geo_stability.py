"""Compare five completed CR15 stability runs using frozen-best test reports."""
import argparse,csv,json,math
from pathlib import Path
PROFILES=['baseline','grad_skip','update_clip','beta095','combined']

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True);args=p.parse_args()
 root=args.run_root;reports={}
 for profile in PROFILES:
  file=root/profile/'GeoTransolver/report.json'
  if not file.is_file():p.error('Missing completed report: '+str(file))
  report=json.loads(file.read_text())
  if report.get('state')!='complete' or report.get('completed_epochs')!=400:p.error(profile+' must complete all 400 epochs before comparison')
  reports[profile]=report
 reference=reports['baseline'];rows=[]
 keys=['seed','scale','amp','batch_cases','learning_rate','lr_patience','lr_factor','lr_threshold','lr_cooldown',
       'min_lr','patience','point_types','loss_mode','field_weights','region_weights','grad_clip','beta1','epochs']
 for profile,report in reports.items():
  if report['cache_identity']!=reference['cache_identity'] or any(report['config'][key]!=reference['config'][key] for key in keys):p.error('Experiment contract differs: '+profile)
  history=json.loads((root/profile/'GeoTransolver/history.json').read_text())
  best=next(row for row in history if row['epoch']==report['best_epoch'])
  stable=report['stability'];test=report['test'];baseline=reference['test'];rmse=test['rmse']
  jumps=[row['epoch'] for previous,row in zip(history,history[1:]) if row['val_loss']>1.5*previous['val_loss']]
  row=dict(profile=profile,best_epoch=report['best_epoch'],best_val_mse=best['val_loss'],test_mse=test['normalized_mse'],
    test_mse_change_percent=100*(test['normalized_mse']/baseline['normalized_mse']-1),training_hours=report['training_seconds']/3600,
    attempted_steps=stable['attempted_steps'],applied_steps=stable['applied_steps'],skipped_steps=stable['skipped_steps'],
    recovery_count=len(report.get('gradient_recoveries',[])),gradient_clipped_steps=stable['gradient_clipped_steps'],update_clipped_layers=stable['update_clipped_layers'],
    validation_jump_count=len(jumps),validation_jump_epochs=jumps,velocity_vector_rmse=math.sqrt(sum(x*x for x in rmse[:3])))
  for field,value,base in zip(['u','v','w','p','T'],rmse,baseline['rmse']):
   row[field+'_rmse']=value;row[field+'_rmse_change_percent']=100*(value/base-1) if base else None
  rows.append(row)
 output=root/'comparison';output.mkdir(exist_ok=True)
 (output/'summary.json').write_text(json.dumps(dict(spike_definition='validation MSE > 1.5 x previous epoch (diagnostic only)',rows=rows),indent=2)+'\n')
 with (output/'summary.csv').open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 lines=['# CR15 stability comparison','', 'All runs completed 400 epochs. Negative test change is better. Validation selects checkpoints.', '',
  '| Profile | Best epoch | Val MSE | Test MSE | Test change | Skipped | Recoveries | Val jumps | Hours |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f'| {r["profile"]} | {r["best_epoch"]} | {r["best_val_mse"]:.7g} | {r["test_mse"]:.7g} | {r["test_mse_change_percent"]:+.2f}% | {r["skipped_steps"]} | {r["recovery_count"]} | {r["validation_jump_count"]} | {r["training_hours"]:.2f} |')
 lines+=['','Validation jumps use a simple adjacent-epoch 1.5x threshold; they are not automatic evidence of destructive spikes.',
         'Skipped batches consume data without an optimizer update, so applied update counts differ; inspect accuracy and elapsed time together.',
         'Single-seed results do not establish statistical significance. Per-field errors are in summary.csv.']
 (output/'comparison.md').write_text('\n'.join(lines)+'\n');print(output.resolve())

if __name__=='__main__':main()
