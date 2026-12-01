"""Validation-only tuning and measured neural scaling experiment."""
from pathlib import Path
from dataclasses import replace
import time
import numpy as np
import pandas as pd
import torch
from .config import seed_all,device_for,dump_json
from .simulator import make_specs,split_specs,generate
from .training import fit_analytics,predict_run,alerts
from .models import FailureAnalytics
from sklearn.metrics import f1_score
from .plots import save

def tune(cfg,out,device='auto',n_trials=50):
    import optuna
    out=Path(out); out.mkdir(parents=True,exist_ok=True); dev=device_for(device); specs=split_specs(make_specs(cfg),cfg.seed); train=[generate(s,cfg) for s in specs['train']]; val=[generate(s,cfg) for s in specs['val']]
    def objective(trial):
        c=replace(cfg,hidden=trial.suggest_categorical('hidden',[32,64,128]),lr=trial.suggest_float('lr',1e-4,3e-3,log=True),quantile=trial.suggest_float('quantile',.90,.995)); seed_all(c.seed,c.threads); m,n,t,h=fit_analytics(train,val,c,dev); yt=[]; yp=[]
        for r in val:
            p=predict_run(m,r,n,c,dev); sl=slice(c.history-1,len(r['x'])-c.horizon); yt.extend(r['anomaly'][sl].ravel()); yp.extend(alerts(p,t)[sl].ravel())
        return f1_score(yt,yp,zero_division=0)
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=cfg.seed)); study.optimize(objective,n_trials=n_trials); study.trials_dataframe().to_csv(out/'optuna_trials.csv',index=False); dump_json(out/'best_parameters.json',{'validation_f1':study.best_value,'parameters':study.best_params,'seed':cfg.seed,'test_accessed':False}); return study.best_params

@torch.no_grad()
def scale(cfg,out,device='auto',sizes=(8,16,32,64,128),repetitions=20):
    seed_all(cfg.seed,cfg.threads); dev=device_for(device); out=Path(out); out.mkdir(parents=True,exist_ok=True); m=FailureAnalytics(cfg).to(dev).eval(); records=[]
    def sync():
        if dev.type=='cuda': torch.cuda.synchronize(dev)
    for n in sizes:
        a=torch.zeros(1,n,n,device=dev); i=torch.arange(n-1,device=dev); a[0,i,i+1]=.8; a[0,i[::3],(i[::3]+2).clamp_max(n-1)]=.5; ctx=torch.zeros(1,n,11,device=dev); ctx[:,:,0]=1; ctx[:,:,4]=1; ctx[:,:,8]=1; b={'x':torch.randn(1,n,cfg.history,26,device=dev),'logs':torch.randint(0,12,(1,n,6),device=dev),'adj':a,'context':ctx,'sla':torch.rand(1,n,5,device=dev)}
        for _ in range(3): m(b)
        sync(); times=[]
        if dev.type=='cuda': torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(repetitions):
            t=time.perf_counter(); m(b); sync(); times.append((time.perf_counter()-t)*1000)
        records.append(dict(nodes=n,edges=int((a>0).sum().item()),mean_ms=float(np.mean(times)),sd_ms=float(np.std(times,ddof=1)),p95_ms=float(np.quantile(times,.95)),cuda_peak_mb=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type=='cuda' else None,device=str(dev)))
    df=pd.DataFrame(records); df.to_csv(out/'scalability.csv',index=False)
    import matplotlib.pyplot as plt
    f,ax=plt.subplots(figsize=(6,3.5)); ax.errorbar(df.nodes,df.mean_ms,yerr=df.sd_ms,marker='o',capsize=3); ax.set(xlabel='Pipeline components',ylabel='Inference latency (ms)'); save(f,out,'scalability'); return df
