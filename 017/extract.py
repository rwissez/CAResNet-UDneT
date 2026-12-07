"""Full WT physics representation: dual-channel triple-band envelope order spectra."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt

ROOT=Path(__file__).resolve().parents[1]
BANDS=((400,1300),(1300,3700),(3700,6300))
SOS=[butter(4,b,fs=48000,btype="bandpass",output="sos") for b in BANDS]


def physics(raw:np.ndarray,speed:float,fs:int):
    if raw.ndim!=2 or raw.shape[1]!=2 or not np.isfinite(raw).all():
        raise ValueError("expected finite [time, 2] input")
    n=int(np.ceil(8*fs/speed))
    if len(raw)<n:raise ValueError("eight revolutions unavailable")
    raw=raw[:n].astype(np.float64)
    t=np.arange(n)/fs
    angle_t=np.arange(2048)/(256*speed)
    spectra=[];severity=[];band_rms=[]
    for channel in (0,1):
        rms=[]
        for sos in SOS:
            wave=sosfiltfilt(sos,raw[:,channel]-raw[:,channel].mean())
            envelope=np.abs(hilbert(wave))
            aligned=np.interp(angle_t,t,envelope)
            centered=aligned-aligned.mean()
            s=np.abs(np.fft.rfft(centered*np.hanning(2048)))
            baseline=median_filter(s,size=41,mode="nearest")
            normalized=np.log1p(s/(baseline+1e-8))
            normalized=normalized/(normalized.max()+1e-8)
            spectra.append(normalized.astype(np.float32))
            e_rms=np.sqrt(np.mean(aligned**2))+1e-8
            variance=np.mean(centered**2)+1e-8
            kurtosis=np.mean(centered**4)/variance**2
            crest=np.max(np.abs(aligned))/e_rms
            severity.extend((np.log1p(e_rms),np.log1p(kurtosis),np.log1p(crest)))
            rms.append(e_rms)
        band_rms.extend((np.log10(rms[1]/rms[0]),np.log10(rms[2]/rms[0])))
    severity.extend(band_rms)
    return np.stack(spectra).astype(np.float32),np.asarray(severity,dtype=np.float32)


def extract(metadata:Path,output:Path):
    output.mkdir(parents=True,exist_ok=True)
    for split in ("train","calib","test","test_ood"):
        frame=pd.read_csv(metadata/f"{split}.csv")
        spectra=np.empty((len(frame),6,1025),dtype=np.float32)
        severity=np.empty((len(frame),22),dtype=np.float32)
        for file,group in frame.groupby("file",sort=True):
            path=ROOT/"data/wt_split"/split/group.iloc[0]["class"]/file
            mat=loadmat(path,variable_names=["Data","SampleRate"])
            raw=np.asarray(mat["Data"],dtype=np.float32)
            fs=int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
            if fs!=48000 or raw.ndim!=2 or raw.shape[1]<2:raise ValueError(str(path))
            for idx,row in group.iterrows():
                start=int(row.context_start);length=int(row.context_length)
                spectra[idx],severity[idx]=physics(raw[start:start+length,:2],float(row.speed),fs)
            print(json.dumps({"split":split,"file":file,"windows":len(group)}),flush=True)
        if not np.isfinite(spectra).all() or not np.isfinite(severity).all():raise ValueError("nonfinite physics")
        np.savez_compressed(output/f"{split}.npz",spectra=spectra,severity=severity,
                            labels=frame.y_true.to_numpy(dtype=np.int64),
                            sample_ids=frame.sample_id.to_numpy(dtype=str))
        frame[["sample_id","window_sha256","file","class","split","speed","y_true"]].to_csv(output/f"{split}.csv",index=False)
    (output/"protocol.json").write_text(json.dumps({"source_metadata":str(metadata),
      "channels":[0,1],"bands_hz":BANDS,"angle_points":2048,"revolutions":8,
      "spectrum":"full 0..128 order, 1025 bins; 41-bin sliding median baseline; log1p and max normalize",
      "severity":"envelope RMS, kurtosis, crest per channel/band plus band2/band1 and band3/band1 log energy ratios",
      "alignment":"same center as A/014 4096 point window; physics uses longer 8-revolution context",
      "reference":"https://www.mdpi.com/2078-2489/17/10/938"},indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--metadata",type=Path,default=ROOT/"016/outputs/features")
    p.add_argument("--output",type=Path,default=ROOT/"017/outputs/physics")
    a=p.parse_args();extract(a.metadata,a.output)
