"""Extract 4096-point centered physical evidence for 018."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, hilbert
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from importlib.util import spec_from_file_location,module_from_spec
sp=spec_from_file_location('p012',ROOT/'012/physical.py'); m=module_from_spec(sp); sp.loader.exec_module(m)

def centered_evidence(x, speed, fs):
    """Same 4096-point center window as the classifier; no multi-revolution padding."""
    x=x.astype(float)-float(np.mean(x)); n=len(x); t=np.arange(n)/fs
    # retain the actual angle span of the window and use a fixed 256 samples/rev grid
    angle=np.linspace(0, n*speed/fs, max(256, int(n*speed/fs*256)), endpoint=False)
    tt=angle/speed; orders=np.fft.rfftfreq(len(angle),1/256)
    out={'rms':float(np.sqrt(np.mean(x*x))),'crest':float(np.max(np.abs(x))/max(np.sqrt(np.mean(x*x)),1e-12))}
    for bi,(lo,hi) in enumerate(m.BANDS,1):
        sos=butter(4,(lo,hi),fs=fs,btype='bandpass',output='sos'); env=np.abs(hilbert(sosfiltfilt(sos,x)))
        a=np.interp(tt,t,env,left=env[0],right=env[-1]); a-=a.mean(); spec=np.abs(np.fft.rfft(a*np.hanning(len(a))))
        floor=float(np.sqrt(np.mean(spec[(orders>=.5)&(orders<=min(20,orders[-1]))]**2)))+1e-12
        for h in (1,2,3,4):
            target=m.FAULT_ORDER*h; mask=np.abs(orders-target)<=max(1/len(a)*256,.125)
            out[f'band{bi}_fault_h{h}']=float(np.max(spec[mask])/floor) if mask.any() else 0.0
        out[f'band{bi}_energy']=float(np.mean(a*a))
    e=[out[f'band{i}_energy'] for i in (1,2,3)]; s=sum(e)+1e-12
    out['band12_ratio']=e[0]/(e[1]+1e-12); out['band23_ratio']=e[1]/(e[2]+1e-12); out['band1_share']=e[0]/s; out['band2_share']=e[1]/s; out['band3_share']=e[2]/s
    return out

def main():
    rows=[]
    for p in sorted((ROOT/'data/wt_split').glob('*/*/*.MAT')):
        mat=loadmat(p,variable_names=['Data','SampleRate']); x=np.asarray(mat['Data']); fs=int(np.asarray(mat['SampleRate']).reshape(-1)[0]); speed=float(p.stem.split('_')[-1])
        # One center window per file for the first audit; the same window is used by both branches.
        start=(len(x)-4096)//2
        for ch in (0,1):
            d=centered_evidence(x[start:start+4096,ch],speed,fs)
            condition=int(p.stem[1]); rows.append({'file':p.name,'class':p.parent.name,'split':p.parent.parent.name,'condition':condition,'speed':speed,'channel':ch,'start':start,**d})
    out=ROOT/'018/outputs'; out.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out/'evidence_features.csv',index=False)
    print(f'wrote {len(rows)} rows to {out/"evidence_features.csv"}')
if __name__=='__main__': main()
