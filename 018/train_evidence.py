"""Train and evaluate an independent five-class physical-evidence classifier."""
from pathlib import Path
import json
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score
ROOT=Path(__file__).resolve().parents[1]
CLASSES=['healthy','broken','missing_tooth','root_crack','wear']

def main():
    p=ROOT/'018/outputs/evidence_features.csv'; df=pd.read_csv(p)
    # Two channels are summarized per file; this keeps the file the unit of analysis.
    num=[c for c in df.columns if c.startswith('band') or c in ('rms','crest')]
    g=df.groupby(['file','class','split','condition','speed'],as_index=False)[num].median()
    tr=g[g.split=='train']; model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',random_state=0))
    model.fit(tr[num],tr['class'])
    rows=[]; summary=[]
    for split in ['train','calib','test','test_ood']:
        d=g[g.split==split].copy(); d['pred']=model.predict(d[num]); d['correct']=d.pred==d['class']
        cm=confusion_matrix(d['class'],d['pred'],labels=CLASSES)
        summary.append({'split':split,'n_files':len(d),'accuracy':accuracy_score(d['class'],d.pred),'macro_f1':f1_score(d['class'],d.pred,labels=CLASSES,average='macro',zero_division=0),'wear_recall':recall_score(d['class'],d.pred,labels=['wear'],average='macro',zero_division=0),'root_crack_recall':recall_score(d['class'],d.pred,labels=['root_crack'],average='macro',zero_division=0),'confusion':json.dumps(cm.tolist())})
        rows.append(d[['file','class','split','condition','speed','pred','correct']])
    out=ROOT/'018/outputs'; pd.concat(rows).to_csv(out/'evidence_predictions.csv',index=False); pd.DataFrame(summary).to_csv(out/'evidence_report.csv',index=False)
    (out/'evidence_model.json').write_text(json.dumps({'model':'standardized class-balanced logistic regression','fit_unit':'file median across channels','features':num,'test_labels_used_for_fit':False},indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__': main()
