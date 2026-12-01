"""Evaluation only: true labels never enter inference or action selection."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,brier_score_loss
from .data import future_targets
from .diagnosis import onset_history
from .training import alerts

def mean(a): return float(np.mean(a)) if len(a) else float('nan')
def safe_metric(fn,y,p):
    try: return float(fn(y,p)) if len(np.unique(y))>1 else float('nan')
    except ValueError: return float('nan')
def ece(y,p,bins=10):
    y=np.asarray(y); p=np.asarray(p); b=np.minimum((p*bins).astype(int),bins-1); return float(sum(np.mean(b==i)*abs(np.mean(p[b==i])-np.mean(y[b==i])) for i in range(bins) if (b==i).any())) if len(y) else float('nan')
def classification(y,p,pred=None):
    y=np.asarray(y).ravel().astype(bool); p=np.asarray(p).ravel(); a=(p>=.5) if pred is None else np.asarray(pred).ravel().astype(bool); neg=~y
    return dict(accuracy=float(accuracy_score(y,a)),precision=float(precision_score(y,a,zero_division=0)),recall=float(recall_score(y,a,zero_division=0)),f1=float(f1_score(y,a,zero_division=0)),roc_auc=safe_metric(roc_auc_score,y,p),pr_auc=safe_metric(average_precision_score,y,p),fpr=mean(a[neg]),brier=float(brier_score_loss(y,np.clip(p,0,1))),ece=ece(y,np.clip(p,0,1)))

def evaluate_detection(runs,preds,thresholds,cfg,diag,model,device):
    ys=[]; scores=[]; lab=[]; fy=[]; fp=[]; sy=[]; sp=[]; times=[]; warning=[]; delays=[]; cases=[]; roots=[]
    for r,p in zip(runs,preds):
        s=r['spec']; aa=alerts(p,thresholds); start=cfg.history-1; end=len(r['x'])-cfg.horizon; sl=slice(start,end); ys.extend(r['anomaly'][sl].ravel()); scores.extend((p['score'][sl]/(thresholds[p['groups'][sl]]+1e-8)).ravel()); lab.extend(aa[sl].ravel()); f,ttf,mask,slay,valid=future_targets(r,cfg.horizon); fy.extend(f[sl].ravel()); fp.extend(p['fail'][sl].ravel()); sy.extend(slay[sl]); sp.extend(1-np.prod(1-p['sla'][sl]/p['sla'].shape[1],axis=1)); times.extend((np.abs(p['ttf'][sl]-ttf[sl])[mask[sl]]*cfg.horizon*cfg.window_seconds).tolist())
        for j in range(r['fail'].shape[1]):
            hit=np.flatnonzero(r['fail'][start:,j]);
            if len(hit):
                ft=start+int(hit[0]); w=np.flatnonzero(p['fail'][max(start,ft-cfg.horizon):ft,j]>=.5)
                if len(w): warning.append((ft-(max(start,ft-cfg.horizon)+int(w[0])))*cfg.window_seconds)
        if s.normal:
            cases.append(dict(run_id=s.run_id,fault='normal',severity=s.severity,mode=s.mode,topology=s.topology,workload=s.workload,false_alarm=bool(aa[start:].any()),detected=False,rank=None)); continue
        t_candidates=np.flatnonzero(aa[max(start,s.onset):].any(-1)); rnk=None; cat_correct=False; path_correct=False; candidate_covered=False; rank_time=None; top=[]; ranks=[]
        if len(t_candidates):
            t=max(start,s.onset)+int(t_candidates[0]); delays.append((t-s.onset)*cfg.window_seconds); import time; tick=time.perf_counter(); top=diag.rank(p,r['adj'][t],t,np.flatnonzero(aa[t]),onset_history(aa,t),thresholds,model,device,r['context'][t]); rank_time=time.perf_counter()-tick; ranks=[i+1 for i,x in enumerate(top) if x['node'] in s.roots]; rnk=min(ranks) if ranks else None; candidate_covered=bool(ranks)
            if top:
                from .simulator import CATEGORIES,CAT
                cat_correct=top[0]['category']==CATEGORIES[CAT[s.fault]]; path=top[0]['path']; path_correct=bool(len(path)>1 and path[0] in s.roots and all(r['adj'][t,u,v]>0 for u,v in zip(path,path[1:])) and r['anomaly'][t,path[-1]])
        roots.append(rnk); cases.append(dict(run_id=s.run_id,fault=s.fault,severity=s.severity,mode=s.mode,topology=s.topology,workload=s.workload,detected=bool(len(t_candidates)),false_alarm=bool(aa[start:s.onset].any()),rank=rnk,all_roots_ranked=len(ranks)==len(s.roots),candidate_covered=candidate_covered,category_correct=cat_correct,path_proxy_correct=path_correct,localization_compute_s=rank_time,ranked=top,true_roots=list(s.roots)))
    a=classification(ys,scores,lab); a.pop('brier'); a.pop('ece'); a.update(detection_delay_s=mean(delays),event_detection_rate=mean([x['detected'] for x in cases if x['fault']!='normal']),normal_run_false_alarm_rate=mean([x['false_alarm'] for x in cases if x['fault']=='normal']))
    f=classification(fy,fp); f.update(ttf_mae_s=mean(times),advance_warning_s=mean(warning),warning_count=len(warning)); rca=dict(top1=mean([r==1 for r in roots]),top3=mean([r is not None and r<=3 for r in roots]),top5=mean([r is not None and r<=5 for r in roots]),mrr=mean([0 if r is None else 1/r for r in roots]),candidate_recall=mean([x['candidate_covered'] for x in cases if x['fault']!='normal']),category_accuracy=mean([x['category_correct'] for x in cases if x['fault']!='normal']),path_proxy_accuracy=mean([x['path_proxy_correct'] for x in cases if x['fault']!='normal']),localization_compute_s=mean([x['localization_compute_s'] for x in cases if x.get('localization_compute_s') is not None])); return dict(anomaly=a,failure=f,sla_forecast=classification(sy,sp),rca=rca),cases

def recovery_metrics(rows):
    rows=[x for x in rows if not x['normal']]; succ=[x for x in rows if x['recovery_success']]; warned=[x for x in rows if x['warning']]; return dict(success_rate=mean([x['recovery_success'] for x in rows]),mttr_s=mean([x['mttr_s'] for x in succ if x['mttr_s'] is not None]),confirmed_count=len(succ),incident_count=len(rows),rollback_rate=mean([x['rollback_count']>0 for x in rows]),recurrence_rate=mean([x['recurrence'] for x in succ]),mean_cost=mean([x['cost'] for x in rows]),mean_disruption=mean([x['disruption'] for x in rows]),post_sla_compliance=mean([x['post_sla_compliant'] for x in rows]),violation_rate=mean([x['violation_rate'] for x in rows]),violation_severity=mean([x['violation_severity'] for x in rows]),pvr_observational=mean([not x['violation_after_warning'] for x in warned]),pvr_matched_no_action=mean([not x['violation_after_warning'] for x in warned if x.get('matched_no_action_violation')]),matched_warning_count=sum(bool(x.get('matched_no_action_violation')) for x in warned),warning_count=len(warned),downtime_s=mean([x['downtime_s'] for x in rows]))

def flatten(d,prefix=''):
    for k,v in d.items():
        key=f'{prefix}.{k}' if prefix else k
        if isinstance(v,dict): yield from flatten(v,key)
        elif isinstance(v,(int,float,np.number)) and not isinstance(v,bool): yield key,v

def aggregate(rows):
    frame=pd.DataFrame(rows); out=[]
    for col in frame.columns:
        if col in ('seed','method'): continue
        v=pd.to_numeric(frame[col],errors='coerce').dropna().to_numpy(); n=len(v)
        if not n: continue
        m=float(v.mean()); sd=float(v.std(ddof=1)) if n>1 else np.nan; margin=float(stats.t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan; out.append(dict(metric=col,n=n,mean=m,sd=sd,ci95_low=m-margin,ci95_high=m+margin))
    return pd.DataFrame(out)

def paired_stats(df,reference='full'):
    rows=[]; ref=df[df.method==reference].set_index('seed')
    for method in df.method.unique():
        if method==reference: continue
        other=df[df.method==method].set_index('seed'); seeds=ref.index.intersection(other.index)
        for metric in ref.columns:
            if metric=='method' or metric not in other: continue
            a=pd.to_numeric(ref.loc[seeds,metric],errors='coerce').to_numpy(float); b=pd.to_numeric(other.loc[seeds,metric],errors='coerce').to_numpy(float); ok=np.isfinite(a)&np.isfinite(b); d=a[ok]-b[ok]
            if len(d)<2: continue
            sd=np.std(d,ddof=1); p=float(stats.ttest_rel(a[ok],b[ok]).pvalue) if sd>0 else (1. if np.allclose(d,0) else 0.); rows.append(dict(method=method,metric=metric,n=len(d),mean_difference=float(d.mean()),p=p,cohen_dz=float(d.mean()/sd) if sd>0 else np.nan))
    if not rows: return pd.DataFrame(columns=['method','metric','n','mean_difference','p','cohen_dz','p_holm'])
    out=pd.DataFrame(rows); idx=np.argsort(out.p.to_numpy()); adj=np.maximum.accumulate(out.p.to_numpy()[idx]*(len(out)-np.arange(len(out)))).clip(0,1); out['p_holm']=np.nan; out.loc[out.index[idx],'p_holm']=adj; return out
