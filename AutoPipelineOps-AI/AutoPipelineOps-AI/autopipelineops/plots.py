from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import networkx as nx

def save(fig,root,name,dpi=600):
    root=Path(root); root.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(root/f'{name}.png',dpi=dpi,bbox_inches='tight'); fig.savefig(root/f'{name}.pdf',bbox_inches='tight'); fig.savefig(root/f'{name}.svg',bbox_inches='tight'); plt.close(fig)

def plot_trial(out,hist,metrics,cases,recovery):
    dest=Path(out)/'figures'; fig,ax=plt.subplots(figsize=(6,3.5)); h=pd.DataFrame(hist); ax.plot(h.epoch,h.train_loss,label='Training'); ax.plot(h.epoch,h.val_loss,label='Validation'); ax.set(xlabel='Epoch',ylabel='Joint loss'); ax.legend(); save(fig,dest,'training_loss')
    fig,ax=plt.subplots(figsize=(6,3.5)); d=metrics['test']['rca']; ax.bar(['Top-1','Top-3','Top-5','MRR'],[d[k] for k in ('top1','top3','top5','mrr')]); ax.set(ylabel='Score',ylim=(0,1)); save(fig,dest,'rca_performance')
    row=next((r for r in recovery if r['actions'] and not r['normal']),None)
    if row:
        tl=pd.DataFrame(row['timeline']); fig,ax=plt.subplots(figsize=(7,3.5)); ax.plot(tl.time_s,tl.risk,label='Measured SLA risk'); ax.plot(tl.time_s,tl.performance,label='Normalized throughput');
        for i,a in enumerate(row['actions']): ax.axvline(tl.time_s.iloc[a['step']],ls='--',alpha=.7,label='Intervention' if i==0 else None)
        ax.set(xlabel='Elapsed time (s)',ylabel='Measured simulation indicator'); ax.legend(); save(fig,dest,'incident_timeline')
    fig,ax=plt.subplots(figsize=(7,3.5)); r=metrics['test']['recovery']; ax.bar(['Recovery success','Post-SLA compliance','Violation rate'],[r[k] for k in ('success_rate','post_sla_compliance','violation_rate')]); ax.set(ylabel='Proportion',ylim=(0,1)); save(fig,dest,'sla_recovery')
    case=next((c for c in cases if c.get('ranked') and c['ranked'][0]['path']),None)
    if case:
        from .simulator import NAMES
        path=case['ranked'][0]['path']; g=nx.DiGraph(); g.add_nodes_from(path); g.add_edges_from(zip(path,path[1:])); fig,ax=plt.subplots(figsize=(6,2.7)); pos={v:(i,0) for i,v in enumerate(path)}; nx.draw_networkx(g,pos,labels={v:NAMES[v] for v in path},ax=ax,node_size=1600,font_size=8,arrows=True); ax.axis('off'); save(fig,dest,'diagnostic_path')

def plot_comparison(df,out):
    for m in ('test.anomaly.f1','test.rca.top1','test.recovery.success_rate','test.recovery.post_sla_compliance','test.recovery.mttr_s'):
        if m not in df: continue
        g=df.groupby('method',sort=False)[m]; a=g.mean(); s=g.std().fillna(0); fig,ax=plt.subplots(figsize=(max(6,len(a)*.7),4)); ax.bar(a.index,a,yerr=s,capsize=3); ax.tick_params(axis='x',rotation=45); ax.set_ylabel(m.split('.')[-1].replace('_',' ')); save(fig,Path(out)/'figures',m.replace('.','_'))
