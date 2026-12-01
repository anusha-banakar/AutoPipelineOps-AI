"""Task-specific external validation; no unavailable modalities or recovery labels are fabricated.
See docs/BENCHMARKS.md for official sources and the precise evaluation protocol.
"""
from pathlib import Path
from collections import defaultdict, deque
import hashlib,re,json, math
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import train_test_split,GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from scipy.special import softmax
import networkx as nx
from .config import dump_json,seed_all,device_for
from .models import LogEncoder
from .evaluation import classification

VOCAB=4096
LEN=64
BLOCK=re.compile(r'blk_-?\d+')
def template_id(msg):
    msg=BLOCK.sub('<block>',msg.lower()); msg=re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}\b','<ip>',msg); msg=re.sub(r'\b0x[0-9a-f]+\b','<hex>',msg); msg=re.sub(r'\d+','<num>',msg); msg=re.sub(r'\s+',' ',msg.strip()); return 1+int.from_bytes(hashlib.blake2b(msg.encode(),digest_size=8).digest(),'little')%(VOCAB-1)
def pad(seqs,length=LEN):
    x=np.zeros((len(seqs),length),np.int64)
    for i,s in enumerate(seqs):
        s=list(s)[-length:]; x[i,:len(s)]=s
    return x

def find_file(path,name):
    p=Path(path)
    if p.is_file(): return p
    matches=sorted(p.rglob(name))
    if len(matches)!=1: raise FileNotFoundError(f'Expected one {name} under {p}, found {len(matches)}')
    return matches[0]

def load_hdfs(path,labels=None,max_lines=None):
    log=find_file(path,'HDFS.log'); label=find_file(labels or (Path(path) if Path(path).is_dir() else log.parent),'anomaly_label.csv'); frame=pd.read_csv(label); cols={c.lower().replace('_','').replace(' ',''):c for c in frame}; blockcol=cols.get('blockid'); labelcol=cols.get('label');
    if not blockcol or not labelcol: raise ValueError('HDFS labels need BlockId and Label columns')
    mapping=dict(zip(frame[blockcol].astype(str),frame[labelcol].astype(str).str.lower())); seq=defaultdict(lambda:deque(maxlen=LEN))
    with log.open(errors='replace') as f:
        for i,line in enumerate(f):
            if max_lines and i>=max_lines: break
            ids=set(BLOCK.findall(line)); parts=line.split(maxsplit=5); msg=parts[-1]; token=template_id(msg)
            for b in ids:
                if b in mapping: seq[b].append(token)
    keys=sorted(seq); valid=[k for k in keys if mapping[k] in ('normal','anomaly')]; return pad([seq[k] for k in valid]),np.array([mapping[k]=='anomaly' for k in valid],int),valid

def load_bgl(path,max_lines=None,window=LEN):
    log=find_file(path,'BGL.log'); seq=[]; lab=[]; ids=[]; tokens=[]; y=False
    with log.open(errors='replace') as f:
        for i,line in enumerate(f):
            if max_lines and i>=max_lines: break
            parts=line.split(maxsplit=9)
            if len(parts)<10: continue
            y|=parts[0]!='-'; tokens.append(template_id(parts[9]));
            if len(tokens)==window: seq.append(tokens); lab.append(int(y)); ids.append(f'line_{i-window+1}'); tokens=[]; y=False
    return pad(seq),np.array(lab),ids

def split_log(y,chronological,seed):
    if len(y)<10 or len(np.unique(y))<2: raise ValueError('Need at least ten samples and both anomaly classes')
    if chronological:
        a=int(.6*len(y)); b=int(.8*len(y)); tr,va,te=np.arange(a),np.arange(a,b),np.arange(b,len(y))
    else:
        tr,hold=train_test_split(np.arange(len(y)),test_size=.4,random_state=seed,stratify=y); va,te=train_test_split(hold,test_size=.5,random_state=seed+1,stratify=y[hold])
    if len(np.unique(y[tr]))<2: raise ValueError('Training partition contains one class; use more data or inspect chronological split')
    if not len(va) or not len(te): raise ValueError('Empty validation/test partition')
    return tr,va,te

class LogAnalytics(nn.Module):
    def __init__(self): super().__init__(); self.encoder=LogEncoder(VOCAB,64,4,max_len=LEN); self.mu=nn.Linear(64,16); self.logvar=nn.Linear(64,16); self.decoder=nn.Sequential(nn.Linear(16,64),nn.GELU(),nn.Linear(64,64)); self.head=nn.Linear(65,1)
    def forward(self,x):
        z=self.encoder(x[:,None,:])[:,0]; m=self.mu(z); lv=self.logvar(z).clamp(-8,6); u=m+torch.randn_like(m)*torch.exp(.5*lv) if self.training else m; rec=(self.decoder(u)-z.detach()).square().mean(-1); kl=-.5*(1+lv-m.square()-lv.exp()).mean(-1); score=rec+.1*kl; return self.head(torch.cat([z,score[:,None]],1)).squeeze(1),score
class DeepLogStyle(nn.Module):
    """Next-event LSTM comparator, a local reimplementation rather than original DeepLog code."""
    def __init__(self): super().__init__(); self.emb=nn.Embedding(VOCAB,32,padding_idx=0); self.rnn=nn.LSTM(32,64,2,batch_first=True); self.head=nn.Linear(64,VOCAB)
    def forward(self,x): return self.head(self.rnn(self.emb(x[:,:-1]))[0])

def choose_cutoff(y,p):
    from sklearn.metrics import precision_recall_curve
    if len(np.unique(y))<2: return .5
    pr,rc,thr=precision_recall_curve(y,p); return float(thr[np.argmax(2*pr[:-1]*rc[:-1]/(pr[:-1]+rc[:-1]+1e-12))]) if len(thr) else .5

def log_benchmark(x,y,ids,chronological,args,out):
    tr,va,te=split_log(y,chronological,args.seed); device=device_for(args.device); model=LogAnalytics().to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001); batch=64; hist=[]; best=float('inf'); state=None; weight=torch.tensor(min(30.,(y[tr]==0).sum()/max(1,(y[tr]==1).sum())),device=device,dtype=torch.float32)
    def predict(model,inds):
        model.eval(); ps=[]; rs=[]
        with torch.no_grad():
            for start in range(0,len(inds),batch):
                v=torch.as_tensor(x[inds[start:start+batch]],device=device); p,r=model(v); ps.extend(p.sigmoid().cpu().numpy()); rs.extend(r.cpu().numpy())
        return np.array(ps),np.array(rs)
    dl=DataLoader(TensorDataset(torch.tensor(x[tr]),torch.tensor(y[tr],dtype=torch.float32)),batch_size=batch,shuffle=True)
    from copy import deepcopy
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for a,b in dl:
            a,b=a.to(device),b.to(device); p,r=model(a); loss=F.binary_cross_entropy_with_logits(p,b,pos_weight=weight)+.25*(r[b==0].mean() if (b==0).any() else r.mean()*0); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        vp,vr=predict(model,va); err=float(np.mean(-(y[va]*np.log(vp+1e-7)+(1-y[va])*np.log(1-vp+1e-7)))); hist.append(dict(epoch=epoch+1,loss=float(np.mean(losses)),validation_bce=err))
        if err<best: best=err; state=deepcopy(model.state_dict())
    model.load_state_dict(state); vp,vr=predict(model,va); p,r=predict(model,te); threshold=choose_cutoff(y[va],vp); q=float(np.quantile(vr[y[va]==0],.97)) if (y[va]==0).any() else float(np.quantile(vr,.97)); results={'log_transformer_variational':classification(y[te],p,p>=threshold),'reconstruction_only':classification(y[te],r,r>=q)}; results['reconstruction_only'].pop('brier'); results['reconstruction_only'].pop('ece')
    # Independent next-event baseline; train exclusively on normal blocks/windows.
    dl_model=DeepLogStyle().to(device); dl_opt=torch.optim.AdamW(dl_model.parameters(),lr=.001); normal=x[tr][y[tr]==0]; seq_loader=DataLoader(TensorDataset(torch.tensor(normal)),batch_size=32,shuffle=True)
    for _ in range(args.epochs):
        dl_model.train()
        for (a,) in seq_loader:
            a=a.to(device); target=a[:,1:]; logits=dl_model(a);
            if not (target!=0).any(): continue
            loss=F.cross_entropy(logits.reshape(-1,VOCAB),target.reshape(-1),ignore_index=0); dl_opt.zero_grad(); loss.backward(); dl_opt.step()
    def surprise(inds):
        dl_model.eval(); score=[]
        with torch.no_grad():
            for start in range(0,len(inds),32):
                a=torch.tensor(x[inds[start:start+32]],device=device); target=a[:,1:]; lp=F.cross_entropy(dl_model(a).transpose(1,2),target,ignore_index=0,reduction='none'); mask=target!=0; score.extend(((lp*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().numpy())
        return np.array(score)
    val_score=surprise(va); test_score=surprise(te); cut=choose_cutoff(y[va],val_score); results['deeplog_style_next_event']=classification(y[te],test_score,test_score>=cut); results['deeplog_style_next_event'].pop('brier'); results['deeplog_style_next_event'].pop('ece'); pd.DataFrame({'sample_id':np.array(ids)[te],'label':y[te],'probability':p,'reconstruction':r,'next_event_surprisal':test_score}).to_csv(out/'predictions.csv',index=False); pd.DataFrame(hist).to_csv(out/'training.csv',index=False); torch.save({'model':model.state_dict(),'threshold':threshold,'reconstruction_threshold':q,'deeplog_style':dl_model.state_dict(),'next_event_threshold':cut},out/'checkpoint.pt'); dump_json(out/'splits.json',{k:[ids[i] for i in v] for k,v in [('train',tr),('val',va),('test',te)]}); return {'dataset':'BGL' if chronological else 'HDFS','protocol':'chronological nonoverlapping windows' if chronological else 'stratified block-level split','counts':{'train':len(tr),'val':len(va),'test':len(te)},'metrics':results,'thresholds':{'classifier':threshold,'reconstruction':q,'next_event':cut}}


def read_table(path):
    if path.suffix=='.parquet': return pd.read_parquet(path)
    if path.suffix=='.csv': return pd.read_csv(path,low_memory=False)
    try:
        d=pd.read_json(path)
        if 'time' in d.columns: return d
    except (ValueError,TypeError): pass
    obj=json.loads(path.read_text());
    if isinstance(obj,dict) and 'data' in obj: obj=obj['data']
    if isinstance(obj,dict) and 'result' in obj: obj=obj['result']
    if isinstance(obj,list) and obj and isinstance(obj[0],dict) and 'values' in obj[0]:
        tables=[]
        for i,s in enumerate(obj):
            name=s.get('metric',{}); name=name if isinstance(name,str) else '_'.join(str(v) for v in name.values()); f=pd.DataFrame(s['values'],columns=['time',name or str(i)]).set_index('time'); tables.append(f)
        return pd.concat(tables,axis=1).reset_index()
    return pd.DataFrame(obj)

def epoch_seconds(v):
    x=pd.to_numeric(v,errors='coerce'); med=float(x.dropna().abs().median()) if x.notna().any() else 0
    if med>1e17: x=x/1e9
    elif med>1e14: x=x/1e6
    elif med>1e11: x=x/1e3
    elif not x.notna().any(): x=pd.to_datetime(v,errors='coerce',utc=True).astype('int64')/1e9
    return x

def case_data(path,root,horizon):
    """Build evidence from pre-fault and fixed post-fault prefix only; root is returned as metadata."""
    m=next((path/k for k in ('metrics.parquet','metrics.csv','data.csv','metrics.json') if (path/k).exists()),None)
    if m is None: raise FileNotFoundError(f'No metrics in {path}')
    df=read_table(m); timecol=next((x for x in ('time','timestamp','Time') if x in df),None)
    if timecol is None: raise ValueError(f'Missing metric time column: {path}')
    inj=float((path/'inject_time.txt').read_text().strip().split()[0]); inj=float(epoch_seconds(pd.Series([inj])).iloc[0]); cutoff=inj+horizon; ts=epoch_seconds(df[timecol]); before=(ts<inj)&(ts>=inj-horizon); after=(ts>=inj)&(ts<=cutoff)
    if not before.any() or not after.any(): raise ValueError(f'No pre/post window in {path}')
    metrics=defaultdict(list); start=defaultdict(list); logs=defaultdict(lambda:np.zeros(3)); traces=defaultdict(lambda:np.zeros(3)); graph=nx.DiGraph()
    for col in df.columns:
        if col==timecol or '_' not in col: continue
        service=col.split('_',1)[0]; series=pd.to_numeric(df[col],errors='coerce'); pre=series[before].dropna(); post=series[after].dropna();
        if len(pre)<2 or len(post)<1: continue
        med=float(pre.median()); scale=max(float(pre.quantile(.75)-pre.quantile(.25)),abs(med)*.05,1e-5); z=np.abs((post-med)/scale).clip(0,100); metrics[service].append(float(z.mean())); hit=z[z>=3]; start[service].append(float(ts.loc[hit.index[0]]-inj) if len(hit) else horizon); graph.add_node(service)
    log=next((path/k for k in ('logs.parquet','logs.csv') if (path/k).exists()),None)
    if log is not None:
        l=read_table(log); tc=next((k for k in ('timestamp','time') if k in l),None); sc=next((k for k in ('container_name','serviceName','service','container') if k in l),None); mc=next((k for k in ('message','log','content') if k in l),None)
        if tc and sc and mc:
            t=epoch_seconds(l[tc]); l=l.assign(_time=t); l=l[(l._time>=inj-horizon)&(l._time<=cutoff)];
            for service,g in l.groupby(sc):
                pre=g[g._time<inj]; post=g[g._time>=inj]; err=lambda a:a[mc].astype(str).str.contains(r'error|exception|fail|timeout',case=False,regex=True).mean() if len(a) else 0.; hashes=lambda a:set(template_id(s) for s in a[mc].astype(str).head(1000)); aa,bb=hashes(pre),hashes(post); logs[str(service)]=np.array([abs(np.log1p(len(post))-np.log1p(len(pre))),max(0.,err(post)-err(pre)),1-len(aa&bb)/max(1,len(aa|bb))]);
    trace=next((path/k for k in ('traces.parquet','traces.csv') if (path/k).exists()),None)
    if trace is not None:
        tr=read_table(trace); tc=next((k for k in ('time','timestamp','startTime') if k in tr),None); sc=next((k for k in ('serviceName','service_name','service') if k in tr),None)
        if tc and sc:
            tr=tr.assign(_time=epoch_seconds(tr[tc])); tr=tr[(tr._time>=inj-horizon)&(tr._time<=cutoff)]
            for service,g in tr.groupby(sc):
                pre=g[g._time<inj]; post=g[g._time>=inj]; dur='duration' if 'duration' in g else None; a=float(pd.to_numeric(pre[dur],errors='coerce').median()) if dur and len(pre) else 0; b=float(pd.to_numeric(post[dur],errors='coerce').median()) if dur and len(post) else 0; traces[str(service)]=np.array([abs(np.log1p(len(post))-np.log1p(len(pre))),np.clip(abs(b-a)/(abs(a)+1),0,100) if np.isfinite(a+b) else 0,1.]);
            if {'spanID','parentSpanID','traceID'}<=set(tr.columns):
                spans={(str(a),str(b)):str(c) for a,b,c in zip(tr.traceID,tr.spanID,tr[sc])}
                for a,b,c in zip(tr.traceID,tr.parentSpanID,tr[sc]):
                    parent=spans.get((str(a),str(b))); child=str(c)
                    if parent is not None and parent!=child and parent in graph and child in graph: graph.add_edge(parent,child)
    services=sorted(metrics)
    if not services: raise ValueError(f'No usable metric series: {path}')
    sev={s:float(np.max(metrics[s])) for s in services}; onset={s:float(np.min(start[s])) for s in services}; X=[]
    for s in services:
        desc=nx.descendants(graph,s); prop=sum(sev.get(v,0)*np.exp(-max(0,onset[s]-onset.get(v,horizon))/max(1,horizon)) for v in desc)/max(1,len(services)); X.append(np.r_[np.mean(metrics[s]),sev[s],1-onset[s]/horizon,prop,graph.out_degree(s),graph.in_degree(s),logs[s],traces[s],float(s in logs and logs[s].any()),float(trace is not None)])
    return np.asarray(X,np.float32),services,root

def rcaeval_benchmark(args,out):
    root=Path(args.data); idx=list(root.rglob('cases.parquet')); records=[]
    if idx:
        d=pd.read_parquet(idx[0]); d=d[d.suite.astype(str).str.upper()==args.suite.upper()];
        for r in d.itertuples():
            path=root/str(r.case)
            if not path.exists():
                paths=list(root.rglob(str(r.case))); path=paths[0] if paths else path
            if path.exists(): records.append((path,str(r.root_cause_service),str(r.dataset)))
    else:
        for p in sorted(root.rglob('inject_time.txt')):
            # Official RE2 path metadata; case name may include benchmark prefix or system folder.
            name=p.parent.name; m=re.match(r'(re[123](?:ob|ss|tt))_(.+)_([^_]+)_\d+$',name,re.I)
            if m and m.group(1).upper().startswith(args.suite.upper()): records.append((p.parent,m.group(2),m.group(1).upper()))
            elif re.search(args.suite.lower(),str(p).lower()):
                m=re.match(r'(.+)_([^_]+)_\d+$',name)
                if m: records.append((p.parent,m.group(1),p.parent.parent.name))
    if args.max_lines: records=records[:args.max_lines]
    cases=[]; skipped=[]
    for path,truth,system in records:
        try:
            x,services,gt=case_data(path,truth,args.horizon); cases.append((path.name,x,services,gt,system))
        except (ValueError,FileNotFoundError,KeyError) as e: skipped.append({'case':path.name,'reason':str(e)})
    if len(cases)<10: raise ValueError(f'Need >=10 usable RCAEval cases, got {len(cases)}; skipped: {skipped[:3]}')
    tr,hold=train_test_split(np.arange(len(cases)),test_size=.4,random_state=args.seed); va,te=train_test_split(hold,test_size=.5,random_state=args.seed+1)
    x=np.concatenate([cases[i][1] for i in tr]); y=np.concatenate([[s==cases[i][3] for s in cases[i][2]] for i in tr]);
    if len(np.unique(y))<2: raise ValueError('No positive root candidates in training; check service name mapping')
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,class_weight='balanced')).fit(x,y); rows=[]
    for i in te:
        cid,x,sv,gt,sys=cases[i]; raw=clf.decision_function(x); rank=[sv[j] for j in np.argsort(-raw)]; base=[sv[j] for j in np.argsort(-x[:,1])]; rows.append({'case':cid,'system':sys,'true_root':gt,'rank':rank.index(gt)+1 if gt in rank else None,'metric_shift_rank':base.index(gt)+1 if gt in base else None,'ranked_candidates':rank,'candidate_covered':gt in rank})
    def metric(key):
        ranks=[r[key] for r in rows]; return dict(top1=float(np.mean([r==1 for r in ranks])),top3=float(np.mean([r is not None and r<=3 for r in ranks])),top5=float(np.mean([r is not None and r<=5 for r in ranks])),mrr=float(np.mean([0 if r is None else 1/r for r in ranks])))
    dump_json(out/'predictions.json',rows); dump_json(out/'skipped.json',skipped); dump_json(out/'splits.json',{k:[cases[i][0] for i in v] for k,v in [('train',tr),('val',va),('test',te)]}); return {'dataset':'RCAEval '+args.suite,'protocol':'case-disjoint split; fixed post-injection prefix with case-local pre-injection reference; task-specific multimodal graph-evidence ranker, not the full simulator model','horizon_s':args.horizon,'counts':{'train':len(tr),'val':len(va),'test':len(te),'skipped':len(skipped)},'metrics':{'multimodal_evidence_ranker':metric('rank'),'metric_shift':metric('metric_shift_rank')}}

ALIBABA_COLS=['task_name','instance_num','job_name','task_type','status','start_time','end_time','plan_cpu','plan_mem']
def load_alibaba(path,max_lines=None,horizon=300):
    p=find_file(path,'batch_task.csv'); df=pd.read_csv(p,header=None,names=ALIBABA_COLS,nrows=max_lines,low_memory=False); df['start_time']=pd.to_numeric(df.start_time,errors='coerce'); df['end_time']=pd.to_numeric(df.end_time,errors='coerce'); df['status']=df.status.astype(str).str.lower(); df=df[(df.start_time>0)&(df.end_time>=df.start_time)&df.status.isin(['terminated','failed'])].copy();
    if df.empty: raise ValueError('No completed or failed tasks in selected data')
    df['label']=((df.status=='failed')&((df.end_time-df.start_time)<=horizon)).astype(int); df['dep_count']=df.task_name.astype(str).str.count('_'); df['start_period']=df.start_time%86400/86400; df['task_type_num']=pd.to_numeric(df.task_type,errors='coerce').fillna(-1); cols=['instance_num','plan_cpu','plan_mem','dep_count','start_period','task_type_num']; x=df[cols].apply(pd.to_numeric,errors='coerce').fillna(-1).to_numpy(np.float32); return x,df.label.to_numpy(),df.job_name.astype(str).to_numpy(),df

def alibaba_benchmark(args,out):
    x,y,groups,df=load_alibaba(args.data,args.max_lines,args.horizon); tr,hold=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=args.seed).split(x,y,groups)); vi,ti=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=args.seed+1).split(x[hold],y[hold],groups[hold])); va,te=hold[vi],hold[ti];
    if len(np.unique(y[tr]))<2: raise ValueError('No failed tasks in training partition; use more of the trace')
    models={'task_start_mlp':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(64,32),random_state=args.seed,max_iter=max(20,args.epochs*10),early_stopping=True)),'logistic_regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,class_weight='balanced'))}; metrics={}; rows=pd.DataFrame({'job_name':groups[te],'label':y[te]})
    for name,m in models.items():
        m.fit(x[tr],y[tr]); p=m.predict_proba(x[te])[:,1]; cut=choose_cutoff(y[va],m.predict_proba(x[va])[:,1]); metrics[name]=classification(y[te],p,p>=cut); rows[name]=p
    rows.to_csv(out/'predictions.csv',index=False); dump_json(out/'splits.json',{k:sorted(set(groups[v])) for k,v in [('train',tr),('val',va),('test',te)]}); return {'dataset':'Alibaba Cluster Trace 2018','protocol':'job-disjoint start-time forecasting from task plan; no end/status leakage; unknown/censored terminal states excluded','horizon_s':args.horizon,'counts':{'train':len(tr),'val':len(va),'test':len(te)},'metrics':metrics}

def download_rcaeval(out,suite,system=None,limit=None):
    from huggingface_hub import hf_hub_download
    root=Path(out); root.mkdir(parents=True,exist_ok=True); repo='phamquiluan/RCAEval'; p=hf_hub_download(repo,'cases.parquet',repo_type='dataset',local_dir=root); idx=pd.read_parquet(p); idx=idx[idx.suite.astype(str).str.upper()==suite.upper()];
    if system: idx=idx[idx.dataset.astype(str).str.upper()==f'{suite}-{system}'.upper()]
    if limit: idx=idx.head(limit)
    for row in idx.itertuples():
        files=['metrics.parquet','inject_time.txt']+(['logs.parquet'] if row.has_logs else [])+(['traces.parquet'] if row.has_traces else [])
        for f in files: hf_hub_download(repo,f'{row.case}/{f}',repo_type='dataset',local_dir=root)
    print(f'Downloaded {len(idx)} cases to {root}')

def run_benchmark(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); seed_all(args.seed)
    if args.dataset in ('hdfs','bgl'):
        x,y,ids=load_hdfs(args.data,args.labels,args.max_lines) if args.dataset=='hdfs' else load_bgl(args.data,args.max_lines); result=log_benchmark(x,y,ids,args.dataset=='bgl',args,out)
    elif args.dataset=='rcaeval': result=rcaeval_benchmark(args,out)
    else: result=alibaba_benchmark(args,out)
    result['seed']=args.seed; result['data_limit']=args.max_lines; dump_json(out/'metrics.json',result); print(json.dumps(result,indent=2)); return result
