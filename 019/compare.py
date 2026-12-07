from pathlib import Path
import pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parents[1]; cls=['healthy','broken','missing_tooth','root_crack','wear']
def main():
    ev=pd.read_csv(ROOT/'018/outputs/evidence_predictions.csv')
    all=[]
    for seed in [0,1,2]:
        for split in ['test','test_ood']:
            p=ROOT / ('019/outputs/m0_40file/caresnet/seed%d/predictions%s.csv' % (seed, '_ood' if split=='test_ood' else ''))
            d=pd.read_csv(p); d['file']=d.file.astype(str)
            # majority CAResNet prediction per original file
            agg=d.groupby('file').agg(y_true=('y_true','first'),pred_m0=('pred',lambda x:x.value_counts().index[0])).reset_index()
            agg['y_true']=agg.y_true.map(dict(enumerate(cls))); agg['pred_m0']=agg.pred_m0.map(dict(enumerate(cls)))
            e=ev[ev.split==split][['file','pred']].rename(columns={'pred':'pred_evidence'})
            j=agg.merge(e,on='file'); j['split']=split; j['seed']=seed
            j['m0_correct']=j.pred_m0==j.y_true; j['evidence_correct']=j.pred_evidence==j.y_true
            j['fixed_wrong_to_right']=(~j.m0_correct)&j.evidence_correct; j['fixed_right_to_wrong']=j.m0_correct&(~j.evidence_correct)
            all.append(j)
    out=pd.concat(all); out.to_csv(ROOT/'019/outputs/m0_vs_evidence_file.csv',index=False)
    print(out.groupby(['split','seed'])[['m0_correct','evidence_correct','fixed_wrong_to_right','fixed_right_to_wrong']].sum().to_string())
    print('\nper speed (evidence-only):')
    print(out.groupby(['split','seed']).apply(lambda x: pd.Series({'m0_acc':x.m0_correct.mean(),'evidence_acc':x.evidence_correct.mean(),'wrong_to_right':x.fixed_wrong_to_right.sum(),'right_to_wrong':x.fixed_right_to_wrong.sum()}),include_groups=False).to_string())
if __name__=='__main__':main()
