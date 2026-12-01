"""Equations 44–57: graph-constrained evidence, calibrated confidence, bounded paths.
Lagged influence is a supervised predictive proxy, not identification of a real causal effect.
"""
from dataclasses import dataclass
import numpy as np
import networkx as nx
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
import torch
from .simulator import CAT,CATEGORIES
from .training import alerts


def cosine(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-8))
def sim(a,b): return np.clip((cosine(a,b)+1)/2,0,1)
def graph_at(adj):
    g=nx.DiGraph(); g.add_nodes_from(range(len(adj))); g.add_weighted_edges_from([(int(i),int(j),float(adj[i,j])) for i,j in zip(*np.where(adj>0))]); return g

def onset_history(alerts_arr,t):
    out=np.full(alerts_arr.shape[1],t+1,dtype=int)
    for j in range(len(out)):
        # Only evidence observed by the current decision time is available.
        hit=np.flatnonzero(alerts_arr[:t+1,j]); out[j]=hit[0] if len(hit) else t+1
    return out

def edge_features(u,v,t,p,adj):
    return np.r_[p['temporal'][max(0,t-2),u],p['temporal'][t,v],adj[u,v],p['score'][max(0,t-2),u],p['score'][t,v]]

class DiagnosticEngine:
    def __init__(self,cfg): self.cfg=cfg; self.temperature=.2; self.causal=None; self.prototypes={}; self.memory=[]; self._memory_arrays=None
    def fit(self,runs,preds):
        X=[]; y=[]; proto={}
        for r,p in zip(runs,preds):
            s=r['spec']; t=min(len(r['x'])-1,s.onset+5)
            if s.normal: continue
            for root in s.roots:
                proto.setdefault(CAT[s.fault],[]).append(p['log'][t,root]); self.memory.append((p['z'][t,root].copy(),r['adj'][t,root].copy(),CAT[s.fault]))
            for k in (max(0,s.onset-2),s.onset+2,t):
                g=graph_at(r['adj'][k]); downstream=set(s.roots)
                for u in s.roots: downstream.update(nx.descendants(g,u))
                for u,v in g.edges:
                    label=bool(k>=s.onset and u in downstream and r['anomaly'][k,u] and r['anomaly'][k,v]); X.append(edge_features(u,v,k,p,r['adj'][k])); y.append(int(label))
        self.prototypes={k:np.mean(v,axis=0) for k,v in proto.items()}
        if len(set(y))>1: self.causal=LogisticRegression(max_iter=400,class_weight='balanced').fit(X,y)
        return self
    def history_score(self,z,a):
        if not self.memory or self.cfg.rca_variant=='no_memory': return 0.
        if self._memory_arrays is None:
            zz=np.stack([v[0] for v in self.memory]); aa=np.stack([v[1] for v in self.memory]); zz=zz/(np.linalg.norm(zz,axis=1,keepdims=True)+1e-8); aa=aa/(np.linalg.norm(aa,axis=1,keepdims=True)+1e-8); self._memory_arrays=(zz,aa)
        zz,aa=self._memory_arrays
        if aa.shape[1]!=len(a): return 0. # different graph sizes: no compatible memory
        scores=.75*(1+zz@(z/(np.linalg.norm(z)+1e-8)))/2+.25*(1+aa@(a/(np.linalg.norm(a)+1e-8)))/2
        return float(np.clip(scores.max(),0,1))
    def _counterfactual(self,model,z,groups,fail,ttf,sla,node,device):
        if model is None: return float(sla[node])
        with torch.no_grad():
            ref=model.centers[int(groups[node])]; f=model.fail(torch.cat([ref,ref.new_zeros(1)])).sigmoid(); tt=torch.nn.functional.softplus(model.ttf(ref)); s=model.sla_head(torch.cat([ref,f,tt])).sigmoid().item()
        # Eq. 75 criticality weights sum to 1; replace one component forecast with normal reference.
        weights=np.ones(len(sla))/len(sla); before=1-np.prod(1-weights*sla); post=sla.copy(); post[node]=s; after=1-np.prod(1-weights*post); return float(np.clip((before-after)/(before+1e-8),0,1))
    def rank(self,p,adj,t,affected,onsets,thresholds,model=None,device=None,context=None):
        g=graph_at(adj); affected=set(map(int,affected)); n=len(adj)
        if not affected: return []
        candidates=set(affected)
        for v in affected: candidates.update(nx.single_source_shortest_path_length(g.reverse(copy=False),v,cutoff=self.cfg.search_depth))
        def temporal(u,v):
            a,b=onsets[u],onsets[v]
            if a>t or b>t: return .12
            return float(np.exp(-max(0,a-b)/2)*np.exp(-abs((b-a)-1)/4))
        def causal(u,v):
            raw=float(self.causal.predict_proba([edge_features(u,v,t,p,adj)])[0,1]) if self.causal is not None else .5
            # Shared context attenuation: use a conservative common-infrastructure proxy.
            if context is not None and context.shape[-1]>=11 and np.argmax(context[u,-3:])==np.argmax(context[v,-3:]): raw*=.75
            return raw
        structural=self.cfg.rca_variant in ('graph','graph_semantic')
        edge={ (u,v): float(adj[u,v])*(1. if structural else causal(u,v)*temporal(u,v)) for u,v in g.edges }
        def paths(u):
            best={u:(1.,[u])}; beam=[(1.,[u])]
            for _ in range(self.cfg.search_depth):
                nxt=[]
                for w,pa in beam:
                    for v in g.successors(pa[-1]):
                        if v in pa: continue
                        q=w*edge[pa[-1],v]; pp=pa+[v]; nxt.append((q,pp))
                        if v not in best or q>best[v][0]: best[v]=(q,pp)
                beam=sorted(nxt,reverse=True)[:self.cfg.beam]
                if not beam: break
            return best
        pathmaps={u:paths(u) for u in candidates}; rows=[]
        for u in sorted(candidates):
            z=p['z'][t,u]; l=p['log'][t,u]; raw=p['score'][t,u]; scale=thresholds[int(p['groups'][t,u])]; severity=float(np.clip(raw/(scale+1e-8)/2,0,1)); path=pathmaps[u]; prop=float(np.mean([path.get(v,(0,[]))[0] for v in affected])); targets=[v for v in affected if v!=u and v in path]; temp=float(np.mean([temporal(u,v) for v in targets])) if targets else (.5 if u in affected else 0.); reach=[v for v in g.successors(u) if v in path]; cau=float(np.mean([causal(u,v) for v in reach])) if reach else 0.
            cat,semantic=max(((k,sim(l,v)) for k,v in self.prototypes.items()),key=lambda a:a[1],default=(-1,0.)); hist=self.history_score(z,adj[u]); impact=self._counterfactual(model,p['z'][t],p['groups'][t],p['fail'][t],p['ttf'][t],p['sla'][t],u,device)
            ev=np.array([severity,temp,cau,prop,semantic,hist,impact]); beta=np.array(self.cfg.beta); variant=self.cfg.rca_variant
            if variant=='correlation':
                # Pearson correlation of recent score trajectories, not trained causal attention.
                recent=p['score'][max(0,t-8):t+1]; vals=[]
                for v in affected:
                    if v==u or len(recent)<3 or recent[:,u].std()<1e-8 or recent[:,v].std()<1e-8: continue
                    vals.append(abs(float(np.corrcoef(recent[:,u],recent[:,v])[0,1])))
                ev[2]=max(vals,default=0.); beta=np.array([.55,.2,.25,0,0,0,0])
            elif variant=='log': beta=np.array([.2,0,0,0,.8,0,0])
            elif variant=='graph': beta=np.array([.25,.15,0,.6,0,0,0])
            elif variant=='graph_semantic': beta=np.array([.25,.1,0,.4,.25,0,0])
            elif variant=='no_memory': beta[5]=0; beta/=beta.sum()
            # Highest-scoring nontrivial propagation explanation; singleton for local incident.
            choices=[path[v] for v in targets]; best_path=max(choices,key=lambda a:a[0],default=(1.,[u]))[1]
            rows.append(dict(node=u,raw_score=float(ev@beta),category=CATEGORIES[cat] if cat>=0 else 'unknown',path=best_path,evidence=ev.tolist()))
        probs=softmax(np.array([r['raw_score'] for r in rows])/max(self.temperature,1e-3)); pm={r['node']:p for r,p in zip(rows,probs)}
        for r,pr in zip(rows,probs):
            u=r['node']; penalty=max((pm[v]*pathmaps[v].get(u,(0,[]))[0] for v in nx.ancestors(g,u) if v in pm),default=0.); r['confidence']=float(pr); r['ranking_score']=float(pr-.15*penalty)
        return sorted(rows,key=lambda r:r['ranking_score'],reverse=True)
    def calibrate(self,runs,preds,thresholds,model,device):
        pairs=[]
        for r,p in zip(runs,preds):
            if r['spec'].normal: continue
            aa=alerts(p,thresholds); s=r['spec']; times=np.flatnonzero(aa[s.onset:].any(-1));
            if not len(times): continue
            t=int(s.onset+times[0]); rank=self.rank(p,r['adj'][t],t,np.flatnonzero(aa[t]),onset_history(aa,t),thresholds,model,device,r['context'][t]); raw=np.array([x['raw_score'] for x in rank]); target=np.array([x['node'] in s.roots for x in rank]);
            if target.any(): pairs.append((raw,target))
        if pairs:
            def loss(logt): return -np.mean([np.log(softmax(x/np.exp(logt))[y].sum()+1e-12) for x,y in pairs])
            self.temperature=float(np.exp(minimize_scalar(loss,bounds=(-5,2),method='bounded').x))
        return self.temperature
