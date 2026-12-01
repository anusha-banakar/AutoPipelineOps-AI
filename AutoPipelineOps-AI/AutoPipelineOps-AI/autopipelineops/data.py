"""Training-only normalization, chronological windows, masked future targets."""
import numpy as np
import torch
from torch.utils.data import Dataset
from .simulator import generate

class Normalizer:
    def fit(self,runs):
        normal=np.concatenate([r['x'][~r['anomaly']] for r in runs]); self.median=np.nanmedian(normal,axis=0); q=np.nanpercentile(normal,[25,75],axis=0); self.iqr=np.maximum(q[1]-q[0],.02); return self
    def transform(self,x):
        mask=~np.isfinite(x); x=np.where(mask,self.median,x); return np.concatenate([np.clip((x-self.median)/self.iqr,-15,15),mask.astype('float32')],-1).astype('float32')
    def state_dict(self): return {'median':self.median.tolist(),'iqr':self.iqr.tolist()}
    @classmethod
    def from_dict(cls,d):
        obj=cls(); obj.median=np.array(d['median'],np.float32); obj.iqr=np.array(d['iqr'],np.float32); return obj


def future_targets(r,h):
    n=len(r['x']); f=r['fail']; out=np.zeros_like(f,np.float32); ttf=np.zeros_like(out); tmask=np.zeros_like(f); sla=np.zeros(n,np.float32); valid=np.arange(n)+h<n
    for t in range(n):
        ahead=f[t+1:min(n,t+h+1)]; s=r['breach'][t+1:min(n,t+h+1)]
        if len(ahead):
            out[t]=ahead.any(0); tmask[t]=ahead.any(0); ttf[t]=np.where(tmask[t],(ahead.argmax(0)+1)/h,0); sla[t]=s.any()
    return out,ttf,tmask,sla,valid

class WindowDataset(Dataset):
    def __init__(self,runs,norm,cfg,stride=1):
        self.runs=runs; self.norm=norm; self.cfg=cfg; self.idx=[]; self.targets=[]
        for i,r in enumerate(runs):
            self.targets.append(future_targets(r,cfg.horizon)); self.idx += [(i,t) for t in range(cfg.history-1,len(r['x'])-cfg.horizon,stride)]
    def __len__(self): return len(self.idx)
    def __getitem__(self,index):
        i,t=self.idx[index]; r=self.runs[i]; f,ttf,tm,sla,valid=self.targets[i]; n=r['x'].shape[1]
        return {'x':self.norm.transform(r['x'][t-self.cfg.history+1:t+1]).transpose(1,0,2),'logs':r['logs'][t],'adj':r['adj'][t],'context':r['context'][t],'sla':r['sla'][t],'anomaly':r['anomaly'][t].astype('float32'),'fail':f[t],'ttf':ttf[t],'ttf_mask':tm[t],'sla_y':np.full(n,sla[t],np.float32)}


def pack_history(records,norm,cfg,device):
    rows=records[-cfg.history:]; rows=[rows[0]]*(cfg.history-len(rows))+rows; r=rows[-1]
    vals={'x':norm.transform(np.stack([a['x'] for a in rows])).transpose(1,0,2),'logs':r['logs'],'adj':r['adj'],'context':r['context'],'sla':r['sla']}
    return {k:torch.as_tensor(v,device=device).unsqueeze(0) for k,v in vals.items()}
