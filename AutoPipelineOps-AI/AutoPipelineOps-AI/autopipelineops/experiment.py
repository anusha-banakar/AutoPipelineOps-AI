"""End-to-end orchestrator. Every output is computed from actual code execution."""
from pathlib import Path
from dataclasses import asdict,replace
import time
import numpy as np
import pandas as pd
import torch
from .config import seed_all,dump_json,device_for
from .simulator import make_specs,split_specs,generate
from .training import fit_analytics,predict_run
from .diagnosis import DiagnosticEngine
from .recovery import Policy,rollout
from .evaluation import evaluate_detection,recovery_metrics,flatten,aggregate,paired_stats
from .plots import plot_trial,plot_comparison

VARIANTS={'full':{},'static':{'model_variant':'static'},'gru':{'model_variant':'gru'},'tcn_gru':{'model_variant':'tcn_gru'},'no_gat':{'model_variant':'no_gat'},'correlation_rca':{'rca_variant':'correlation'},'log_rca':{'rca_variant':'log'},'graph_rca':{'rca_variant':'graph'},'graph_semantic':{'rca_variant':'graph_semantic'},'no_memory':{'rca_variant':'no_memory'},'rule_recovery':{'policy_variant':'rule'},'no_learning':{'policy_variant':'no_learning'},'no_sla':{'policy_variant':'no_sla'},'dqn':{'policy_variant':'dqn'}}

def run_trial(cfg,out,device='auto',figures=True):
    start=time.perf_counter(); out=Path(out); out.mkdir(parents=True,exist_ok=True); seed_all(cfg.seed,cfg.threads); dev=device_for(device); dump_json(out/'config.json',asdict(cfg)); specs=split_specs(make_specs(cfg),cfg.seed); dump_json(out/'splits.json',{k:[asdict(s) for s in v] for k,v in specs.items()}); print(f'Generating corpus: { {k:len(v) for k,v in specs.items()} }',flush=True)
    runs={k:[generate(s,cfg) for s in v] for k,v in specs.items()}; model,norm,thresholds,hist=fit_analytics(runs['train'],runs['val'],cfg,dev); pd.DataFrame(hist).to_csv(out/'training.csv',index=False); print('Frozen model: computing causal-window predictions',flush=True); t0=time.perf_counter(); preds={k:[predict_run(model,r,norm,cfg,dev) for r in v] for k,v in runs.items()}; latency=(time.perf_counter()-t0)/sum(len(r['x']) for v in runs.values() for r in v); diag=DiagnosticEngine(cfg).fit(runs['train'],preds['train']); diag.calibrate(runs['val'],preds['val'],thresholds,model,dev); print(f'RCA temperature {diag.temperature:.5f}; training recovery policy',flush=True)
    policy=Policy(cfg,dev); ids=[i for i,s in enumerate(specs['train']) if not s.normal]; rng=np.random.default_rng(cfg.seed+8); rng.shuffle(ids); online=min(cfg.online_incidents,max(0,len(ids)-1)); offline=ids[:-online] if online else ids; later=ids[-online:] if online else []; ph=[]
    for i in offline:
        rollout(specs['train'][i],cfg,model,norm,thresholds,diag,policy,dev,learn=True,explore=True,precomputed=preds['train'][i])
    ph+=policy.fit(cfg.policy_epochs)
    for i in later:
        rollout(specs['train'][i],cfg,model,norm,thresholds,diag,policy,dev,learn=True,explore=bool(rng.random()<.15),precomputed=preds['train'][i]); ph+=policy.fit(1)
    pd.DataFrame({'update':range(1,len(ph)+1),'loss':ph}).to_csv(out/'policy_training.csv',index=False); print(f'Policy frozen: {len(policy.replay)} training transitions',flush=True)
    torch.save({'config':asdict(cfg),'model':model.state_dict(),'normalizer':norm.state_dict(),'thresholds':thresholds.tolist(),'policy':policy.net.state_dict(),'temperature':diag.temperature,'prototypes':{k:v.tolist() for k,v in diag.prototypes.items()},'causal_coef':diag.causal.coef_.tolist() if diag.causal is not None else None,'causal_intercept':diag.causal.intercept_.tolist() if diag.causal is not None else None,'diagnostic_memory':[(a.tolist(),b.tolist(),c) for a,b,c in diag.memory],'action_memory':[(a.tolist(),b,c) for a,b,c in policy.memory]},out/'checkpoint.pt')
    metrics={}; all_cases=[]; all_rec=[]
    for group in ('val','test','unseen'):
        if not runs[group]: continue
        print(f'Evaluating {group} ({len(runs[group])} runs)',flush=True); met,cases=evaluate_detection(runs[group],preds[group],thresholds,cfg,diag,model,dev); rec=[rollout(s,cfg,model,norm,thresholds,diag,policy,dev,precomputed=p) for s,p in zip(specs[group],preds[group])]; 
        for record,no_action in zip(rec,runs[group]):
            w=record['warning_step']; record['matched_no_action_violation']=bool(no_action['breach'][w+1:min(len(no_action['breach']),w+cfg.horizon+1)].any()) if w is not None else None
        met['recovery']=recovery_metrics(rec); metrics[group]=met
        for c in cases: c['split']=group
        for r in rec: r['split']=group
        all_cases+=cases; all_rec+=rec
    metrics['compute']={'model_parameters':sum(p.numel() for p in model.parameters()),'mean_batched_inference_s_per_window':latency,'training_policy_transitions':len(policy.replay),'total_wall_s':time.perf_counter()-start}; dump_json(out/'metrics.json',metrics); dump_json(out/'diagnoses.json',all_cases); dump_json(out/'recovery.json',all_rec); pd.DataFrame([{k:v for k,v in r.items() if k not in ('timeline','actions','rank')} for r in all_rec]).to_csv(out/'recovery_incidents.csv',index=False); pd.DataFrame([{k:v for k,v in c.items() if k not in ('ranked','true_roots')} for c in all_cases]).to_csv(out/'diagnosis_incidents.csv',index=False)
    cr=pd.DataFrame(all_cases); rr=pd.DataFrame(all_rec)
    for key in ('fault','severity','workload','topology','mode'):
        temp=cr[cr.fault!='normal'].copy(); temp['top1']=temp['rank']==1; diag_group=temp.groupby(['split',key]).agg(incidents=('run_id','size'),event_detection=('detected','mean'),top1=('top1','mean')).reset_index(); rec_group=rr[~rr.normal].groupby(['split',key]).agg(recovery_success=('recovery_success','mean'),sla_compliance=('post_sla_compliant','mean'),mttr_s=('mttr_s','mean')).reset_index(); diag_group.merge(rec_group,on=['split',key],how='outer').to_csv(out/f'by_{key}.csv',index=False)
    if figures: plot_trial(out,hist,metrics,[x for x in all_cases if x['split']=='test'],[x for x in all_rec if x['split']=='test'])
    return dict(flatten(metrics))

def run_suite(cfg,out,methods,device='auto',figures=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rows=[]
    for method in methods:
        if method not in VARIANTS: raise ValueError(f'Unknown variant {method}')
        for seed in range(cfg.seed,cfg.seed+cfg.trials):
            c=replace(cfg,seed=seed,**VARIANTS[method]); result=run_trial(c,out/method/f'seed_{seed:02}',device,figures); rows.append({'method':method,'seed':seed}|result); df=pd.DataFrame(rows); df.to_csv(out/'trial_metrics.csv',index=False)
    for method,g in df.groupby('method'): aggregate(g).to_csv(out/f'aggregate_{method}.csv',index=False)
    paired_stats(df).to_csv(out/'paired_tests.csv',index=False)
    if figures and len(methods)>1: plot_comparison(df,out)
    return df
