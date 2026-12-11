import csv, json
from pathlib import Path
p=Path(__file__).resolve().parent.parent/'phase3_unified_diagnosis'/'outputs'
def rows(n):
 with (p/n).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
s=rows('external_holdout_summary.csv'); f=rows('external_holdout_per_file.csv'); d=rows('unified_4variant_summary.csv')
v=next(x for x in s if x['model']=='V4_Unified_Joint_Unc' and x['slice']=='all_holdout')
assert len(f)==40 and int(v['n_files'])==40
out={'phase3_v4_holdout':{k:v[k] for k in ('n_windows','window_acc','macro_f1','file_prob_correct','nll','ece','auroc_epi')},'file_accuracy_recomputed':sum(int(x['v4_correct']) for x in f),'false_accept_files':[x['file'] for x in f if x['final_action']=='ACCEPT' and x['v4_correct']=='0'],'source_files':len(f)}
assert out['file_accuracy_recomputed']==29
assert len(out['false_accept_files'])==4
(Path(__file__).parent/'baseline_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
