from copy import deepcopy
import numpy as np
import torch
from torch.utils.data import DataLoader
from .models import FailureAnalytics,joint_loss
from .data import WindowDataset,Normalizer,pack_history
from .simulator import LOG_VOCAB,CATEGORIES,CAT


def fit_analytics(train,val,cfg,device):
    norm=Normalizer().fit(train); model=FailureAnalytics(cfg,vocab=len(LOG_VOCAB)).to(device); opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr); dl=DataLoader(WindowDataset(train,norm,cfg,cfg.train_stride),batch_size=cfg.batch_size,shuffle=True); vl=DataLoader(WindowDataset(val,norm,cfg,cfg.train_stride),batch_size=cfg.batch_size); best=float('inf'); state=None; hist=[]; wait=0
    for e in range(cfg.epochs):
        model.train(); losses=[]
        for b in dl:
            b={k:v.to(device) for k,v in b.items()}; opt.zero_grad(); o=model(b,update_centers=True); loss=joint_loss(o,b); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); losses.append(loss.item())
        model.eval(); vv=[]
        with torch.no_grad():
            for b in vl:
                b={k:v.to(device) for k,v in b.items()}; vv.append(joint_loss(model(b),b).item())
        v=float(np.mean(vv)) if vv else float(np.mean(losses)); hist.append({'epoch':e+1,'train_loss':float(np.mean(losses)),'val_loss':v}); print(f'epoch {e+1}: train={np.mean(losses):.5f}, val={v:.5f}',flush=True)
        if v<best-1e-6: best=v; state=deepcopy(model.state_dict()); wait=0
        else: wait+=1
        if wait>=cfg.patience: break
    model.load_state_dict(state); model.eval()
    # Refit reference centers from frozen model and normal TRAIN samples only.
    with torch.no_grad():
        sums=torch.zeros_like(model.centers); counts=torch.zeros_like(model.center_counts)
        for b in DataLoader(WindowDataset(train,norm,cfg,cfg.train_stride),batch_size=cfg.batch_size):
            b={k:v.to(device) for k,v in b.items()}; z,_,_=model.encode(b); g=model.groups(b['context']); mask=b['anomaly']==0
            for k in range(9):
                sel=mask&(g==k); sums[k]+=z[sel].sum(0); counts[k]+=sel.sum()
        model.centers.copy_(sums/counts[:,None].clamp_min(1)); model.center_counts.copy_(counts)
    # Keep score scale fixed to training-time scale, ensuring forecasting inputs are identical.
    thresholds=calibrate_thresholds(model,val,norm,cfg,device)
    return model,norm,thresholds,hist

@torch.no_grad()
def calibrate_thresholds(model,runs,norm,cfg,device):
    buckets=[[] for _ in range(9)]
    for b in DataLoader(WindowDataset(runs,norm,cfg,2),batch_size=cfg.batch_size):
        b={k:v.to(device) for k,v in b.items()}; o=model(b); s=o['score'].cpu().numpy(); g=o['groups'].cpu().numpy(); normal=b['anomaly'].cpu().numpy()==0
        for k in range(9): buckets[k].extend(s[normal&(g==k)].tolist())
    pool=[v for a in buckets for v in a]
    if not pool: raise ValueError('No normal validation windows for thresholds')
    global_q=float(np.quantile(pool,cfg.quantile)); return np.array([np.quantile(a,cfg.quantile) if len(a)>=20 and cfg.model_variant!='static' else global_q for a in buckets],np.float32)

@torch.no_grad()
def predict_run(model,r,norm,cfg,device):
    # Batched causal inference using past windows only; include final windows for recovery monitoring.
    rows=[]; n=len(r['x']); history=cfg.history
    for start in range(0,n,cfg.batch_size):
        ts=range(start,min(n,start+cfg.batch_size)); xx=np.stack([r['x'][np.maximum(0,np.arange(t-history+1,t+1))] for t in ts]); batch={'x':norm.transform(xx).transpose(0,2,1,3)}
        for k in ('logs','adj','context','sla'): batch[k]=r[k][list(ts)]
        o=model({k:torch.as_tensor(v,device=device) for k,v in batch.items()}); rows.append({k:(v.sigmoid() if k in ('fail','sla','ano') else v).cpu().numpy() for k,v in o.items() if k not in ('rec','kl','components')})
    return {k:np.concatenate([r[k] for r in rows],axis=0) for k in rows[0]}

@torch.no_grad()
def predict_live(model,records,norm,cfg,device):
    o=model(pack_history(records,norm,cfg,device)); return {k:(v.sigmoid() if k in ('fail','sla','ano') else v)[0].cpu().numpy() for k,v in o.items() if k not in ('rec','kl','components')}

def alerts(pred,thresholds):
    raw=pred['score']>thresholds[pred['groups']]; out=np.zeros_like(raw); out[1:]=raw[1:]&raw[:-1]; return out
