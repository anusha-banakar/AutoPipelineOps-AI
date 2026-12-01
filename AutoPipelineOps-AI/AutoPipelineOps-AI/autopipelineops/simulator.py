"""Discrete-time, causal queue/service simulator. Labels are separate from observables.
All numerical outputs from this module are SIMULATED, not physical measurements.
"""
from dataclasses import dataclass, asdict
import numpy as np
import networkx as nx
from sklearn.model_selection import train_test_split

NAMES=('edge_source','connector','broker','batch_etl','stream_etl','storage','sink','orchestrator')
METRICS=('cpu','memory','disk','queue','latency','throughput','error','freshness','bad_records','retry','availability','span_ms','events')
# generic symptoms (not fault IDs). zero is padding.
LOG_VOCAB=('PAD','operation completed','queue growing','request slow','request failed','retry scheduled','record rejected','resource pressure','service unavailable','dependency delayed','write stalled','schedule delayed')
KNOWN=('source_delay','missing_records','schema_drift','malformed_input','connector_timeout','task_crash','cpu_saturation','memory_pressure','disk_full','network_delay','queue_congestion','auth_failure','checkpoint_loss','compound')
UNSEEN=('dependency_deadlock','retry_storm','intermediate_loss')
CATEGORIES=('source_quality','schema_processing','infrastructure','network_connector','storage_state','orchestration','compound')
CAT={k:c for k,c in zip(KNOWN+UNSEEN,[0,0,1,1,3,1,2,2,2,3,3,3,4,6,5,5,4])}
ACTIONS=('observe','retry','restart','replace','reconnect','scale','invalidate_cache','reconcile_schema','reroute','fallback','restore_checkpoint','reschedule','isolate','degraded_service','escalate')
REVERSIBLE={0,1,4,5,11,14}
TARGETS={'source_delay':[0],'missing_records':[0],'schema_drift':[0,3,4],'malformed_input':[0,1,3,4],'connector_timeout':[1,2],'task_crash':[3,4,5],'cpu_saturation':[2,3,4,5],'memory_pressure':[2,3,4],'disk_full':[2,5,6],'network_delay':[1,2,5],'queue_congestion':[2,3,4],'auth_failure':[1,5,6],'checkpoint_loss':[3,4,5],'dependency_deadlock':[3,4,7],'retry_storm':[1,2,7],'intermediate_loss':[3,4,5]}
@dataclass(frozen=True)
class Spec:
    run_id: str; seed: int; fault: str; severity: float; mode: int; workload: int; topology: int; onset: int; roots: tuple; secondary: str=''; normal: bool=False


def make_specs(cfg):
    # Fixed corpus across trials; only partitions/training randomness vary with seed.
    rng=np.random.default_rng(13819); specs=[]
    for group,count,types in [('known',cfg.known_incidents,KNOWN),('unseen',cfg.unseen_incidents,UNSEEN),('normal',cfg.normal_incidents,('normal',))]:
        for i in range(count):
            f=types[i%len(types)]; secondary=''; roots=()
            if f=='compound':
                pair=[('queue_congestion','cpu_saturation'),('schema_drift','task_crash')][(i//len(KNOWN))%2]; secondary=pair[1]
                a=int(rng.choice(TARGETS[pair[0]])); b=int(rng.choice([x for x in TARGETS[secondary] if x!=a])); roots=(a,b)
            elif f!='normal': roots=(int(rng.choice(TARGETS[f])),)
            specs.append(Spec(f'{group}-{i:05}',int(rng.integers(2**31)),f,float(rng.choice([.35,.65,.9])),int(rng.integers(3)),int(rng.integers(3)),int(rng.integers(3)),int(rng.integers(max(cfg.history+3,14),max(cfg.history+4,cfg.steps//2))),roots,secondary,f=='normal'))
    return specs


def split_specs(specs,seed):
    known=[s for s in specs if not s.normal and s.fault not in UNSEEN]; normal=[s for s in specs if s.normal]; unseen=[s for s in specs if s.fault in UNSEEN]
    # exact global proportions for full profile; tiny profiles use shuffled split if stratification infeasible.
    def split(seq, stratify):
        if len(seq)<5: return seq,[],[]
        n_hold=round(.4*len(seq)); n_val=n_hold//2
        labels=[s.fault for s in seq] if stratify else None
        try: tr,hold=train_test_split(seq,test_size=n_hold,random_state=seed,stratify=labels)
        except ValueError: tr,hold=train_test_split(seq,test_size=n_hold,random_state=seed)
        try: va,te=train_test_split(hold,train_size=n_val,random_state=seed+1,stratify=[s.fault for s in hold] if stratify else None)
        except ValueError: va,te=train_test_split(hold,train_size=n_val,random_state=seed+1)
        return list(tr),list(va),list(te)
    a,b,c=split(known,True); d,e,f=split(normal,False)
    return dict(train=a+d,val=b+e,test=c+f,unseen=unseen)


def violations(metrics):
    # upper: latency, freshness, errors; lower: throughput relative to demand, availability.
    y=np.asarray(metrics,float); upper=np.array([1.8,3.5,.12]); lower=np.array([.60,.9])
    return np.concatenate([np.maximum(0,(y[:3]-upper)/upper),np.maximum(0,(lower-y[3:])/lower)])

class HybridEnv:
    def __init__(self,spec,cfg):
        self.spec=spec; self.cfg=cfg; self.n=len(NAMES); self.t=0
        self.rng=np.random.default_rng(spec.seed); self.graph=nx.DiGraph(); self.graph.add_nodes_from(range(self.n))
        edges=[(0,1),(1,2),(2,3),(2,4),(3,5),(4,5),(5,6),(7,3),(7,4)]
        if spec.topology==1: edges+=[(1,4)]
        if spec.topology==2: edges.remove((3,5)); edges+=[(3,6)]
        self.graph.add_edges_from(edges); self.base=np.array([125,130,145,85,85,160,170,100],float)
        self.queue=np.zeros(self.n); self.pressure=np.zeros(self.n); self.capscale=np.ones(self.n); self.repaired=set(); self.pending={}; self.suppressed={}; self.isolated=set(); self.cost=0.; self.disruption=0.; self.action_count=0
        self.checkpoint=np.ones(self.n,dtype=bool); self.protected=np.zeros(self.n,dtype=bool); self.last=None; self.records=[]
        self.exogenous=self.rng.normal(0,.045,(cfg.steps,self.n,4)); self.arrival_noise=self.rng.normal(0,4,cfg.steps)
        self.faults=[]
        if spec.fault=='compound':
            f='queue_congestion' if spec.secondary=='cpu_saturation' else 'schema_drift'; self.faults=[(spec.roots[0],f,spec.onset),(spec.roots[1],spec.secondary,spec.onset+2)]
        elif not spec.normal: self.faults=[(spec.roots[0],spec.fault,spec.onset)]
    def adjacency(self):
        a=np.zeros((self.n,self.n),np.float32)
        for u,v in self.graph.edges: a[u,v]=.85 if u!=7 else .6
        return a
    def active(self): return [(u,f) for u,f,t in self.faults if self.t>=t and (u,f) not in self.repaired and self.suppressed.get(u,-1)<self.t]
    def demand(self):
        t=self.t; level=[60.,85.,105.][self.spec.workload]; wave=1+.13*np.sin(t/6)
        if self.spec.mode==0: wave=.8+.35*(t%18<10)
        elif self.spec.mode==2: wave=.72+.55*(t%12<4)
        # Exogenous normal workload shift independently of injected faults.
        if self.spec.topology==2 and t>self.cfg.steps*.7: wave*=1.15
        return max(15,level*wave+self.arrival_noise[min(t,self.cfg.steps-1)])
    def feasible(self,node):
        m=np.ones(len(ACTIONS),bool); m[2]=m[3]=not self.protected[node]; m[5]=self.capscale[node]<1.8; m[8]=node not in self.isolated and node in (1,2,3,4,5); m[9]=node in (0,1,2,3,4,5); m[10]=self.checkpoint[node] and not self.protected[node]; m[7]=node in (0,1,3,4); m[12]=node not in self.isolated and node not in (0,6,7) and not self.protected[node]; m[4]=node in (0,1,2,5,6); m[11]=node in (3,4,7); return m
    def action(self,node,a):
        """Execute one sandbox intervention. Effect depends on simulated fault mechanism, not sampled success labels."""
        if not 0<=node<self.n or not 0<=a<len(ACTIONS) or not self.feasible(node)[a]: return False,0.,0.
        if a in (0,14): return True,0.,0.
        costs=[0,.02,.10,.18,.04,.20,.05,.10,.14,.16,.23,.06,.12,.10,0]; disruption=[0,.01,.15,.20,.03,.03,.02,.05,.08,.08,.20,.03,.18,.06,0]
        c,d=costs[a],disruption[a]; self.cost+=c; self.disruption+=d; self.action_count+=1
        # Accepted commands can still fail to address the initiating condition.
        mitigations={1:{'connector_timeout'},2:{'task_crash','memory_pressure','retry_storm','dependency_deadlock'},3:{'task_crash','memory_pressure','disk_full','retry_storm'},4:{'connector_timeout','auth_failure','network_delay'},5:{'cpu_saturation','memory_pressure','queue_congestion'},6:{'intermediate_loss','disk_full'},7:{'schema_drift','malformed_input'},8:{'network_delay','queue_congestion','connector_timeout','dependency_deadlock'},9:{'source_delay','missing_records','task_crash','auth_failure','disk_full','checkpoint_loss'},10:{'checkpoint_loss','intermediate_loss','task_crash'},11:{'dependency_deadlock','retry_storm'},12:{'malformed_input','schema_drift','retry_storm'},13:{'queue_congestion','cpu_saturation'}}
        if a==5: self.capscale[node]=min(1.8,self.capscale[node]+.4)
        if a in (2,3,6,10): self.queue[node]*=.4; self.pressure[node]*=.5
        if a in (8,9,12):
            self.capscale[node]=max(self.capscale[node],1.15)
            if a==12: self.isolated.add(node)
            # Route alternatives are observable topology changes.
            if node in (3,4) and self.graph.has_edge(node,5): self.graph.remove_edge(node,5); self.graph.add_edge(node,6)
        if a in (2,3,10): self.pending[node]=self.t+1
        for u,f in self.active():
            if u==node and f in mitigations.get(a,set()):
                # Low-impact retry may only temporarily suppress a persistent problem.
                if a==1 and self.spec.severity>.5: self.suppressed[u]=self.t+3
                else: self.repaired.add((u,f))
                if f=='checkpoint_loss' and a==9: self.checkpoint[u]=True
        return True,c,d
    def step(self):
        if self.t>=self.cfg.steps: raise StopIteration
        t=self.t; n=self.n; demand=self.demand(); s=self.spec.severity; noise=self.exogenous[t]; adj=self.adjacency(); active=self.active()
        cap=self.base*self.capscale; err=np.zeros(n); extra=np.zeros(n); avail=np.ones(n); quality=np.zeros(n); root_load=np.zeros(n)
        for u,f in active:
            if f in ('source_delay','missing_records'): cap[u]*=1-.8*s; extra[u]+=2*s; quality[u]+=.25*s if f=='missing_records' else .01
            if f in ('schema_drift','malformed_input','intermediate_loss'): quality[u]+=.65*s; err[u]+=.30*s; cap[u]*=1-.45*s
            if f in ('connector_timeout','network_delay','auth_failure'): cap[u]*=1-.8*s; extra[u]+=4*s; err[u]+=.40*s
            if f in ('task_crash','dependency_deadlock','checkpoint_loss'): cap[u]*=1-.99*s; avail[u]-=.8*s; err[u]+=.55*s; extra[u]+=3*s
            if f in ('cpu_saturation','memory_pressure','disk_full','queue_congestion','retry_storm'): cap[u]*=1-.75*s; root_load[u]+=s; err[u]+=.20*s; extra[u]+=1.8*s
            if f=='checkpoint_loss': self.checkpoint[u]=False
        for u,until in self.pending.items():
            if t<=until: cap[u]*=.3; avail[u]*=.6
        thru=np.zeros(n); latency=np.zeros(n); q=self.queue.copy(); upstream=np.zeros(n)
        for u in nx.topological_sort(self.graph):
            preds=[v for v in self.graph.predecessors(u) if v!=7]; incoming=demand if u in (0,7) else (sum(thru[v] for v in preds) if preds else demand)
            if u in (3,4): incoming*=.5 if len(preds)==1 else .45
            incoming=max(0,incoming*(1+noise[u,0])); upstream[u]=sum(latency[v] for v in preds)/max(len(preds),1)
            if preds: quality[u]=min(.95,quality[u]+max(quality[v] for v in preds)*.85); err[u]+=max(err[v] for v in preds)*.25
            cap[u]*=max(.7,1+noise[u,1]); served=min(incoming+q[u],max(cap[u],1)); self.queue[u]=min(6000,max(0,q[u]+incoming-served)); thru[u]=served*(1-min(err[u],.9)); latency[u]=.20+served/(cap[u]+1)*.50+self.queue[u]/(cap[u]+1)+extra[u]+.38*upstream[u]; avail[u]=max(0,avail[u]-min(.25,err[u]*.2))
        cpu=np.clip(thru/(self.base*self.capscale)+root_load*.9+noise[:,2],0,1.4); self.pressure=.88*self.pressure+.12*(cpu+root_load); mem=np.clip(.30+.5*self.pressure+.35*root_load+noise[:,3],0,1.5); disk=np.clip(.25+self.queue/3000+.45*root_load,0,1.4)
        freshness=latency+np.maximum(0,demand-thru)/(demand+1)*.7; retry=np.minimum(10,np.floor(err*12+np.maximum(latency-1,0)*.25)); events=retry+(avail<.8)+(quality>.1)
        x=np.stack([cpu,mem,disk,self.queue/100,latency,thru/100,err,freshness,quality,retry,avail,latency*1000,events],axis=-1).astype('float32')
        logs=np.zeros((n,6),np.int64)
        for u in range(n):
            tokens=[1]; tokens += [2] if self.queue[u]>20 else []; tokens += [3] if latency[u]>1.5 else []; tokens += [4] if err[u]>.12 else []; tokens += [5] if retry[u]>0 else []; tokens += [6] if quality[u]>.08 else []; tokens += [7] if cpu[u]>.85 or mem[u]>.85 or disk[u]>.85 else []; tokens += [8] if avail[u]<.8 else []; tokens += [9] if upstream[u]>1.5 else []; tokens += [10] if u==5 and latency[u]>1.5 else []; tokens += [11] if u==7 and latency[u]>1.5 else []
            logs[u,:min(6,len(tokens))]=tokens[-6:]
        # SLA uses end-to-end sink and actual quality / delivery, not injected labels.
        sm=np.array([latency[6],freshness[6],max(quality[6],err[6]),thru[6]/(demand+1),min(avail[6],avail[5])],np.float32); vv=violations(sm); risk=float(np.mean(np.clip(vv,0,2)))
        context=np.tile(np.r_[np.eye(3)[self.spec.mode],demand/125, np.eye(3)[self.spec.workload]],(n,1)).astype('float32'); context=np.c_[context,self.capscale.astype('float32'),np.tile(np.eye(3)[[0,1,1,2,2,2,2,1]],(1,1)).astype('float32')]
        sla=np.tile(np.r_[sm[:3]/[1.8,3.5,.12],sm[3:]/[.6,.9]],(n,1)).astype('float32')
        # Failure is a measurable service failure, not merely the injection time.
        failure=(avail<.55)|(err>.30)|(quality>.35)|(latency>7)|(self.queue>850)
        # For synthetic labels, affected propagation is restricted to downstream nodes with observed symptoms.
        anomaly=np.zeros(n,bool)
        for u,f in active:
            anomaly[u]=True
            for v in nx.descendants(self.graph,u): anomaly[v]|=(latency[v]>1.5 or quality[v]>.08 or err[v]>.10 or thru[v]<.28*demand)
        row=dict(x=x,logs=logs,adj=adj,context=context,sla=sla,anomaly=anomaly,fail=failure,risk=risk,breach=bool(np.any(vv>1e-6)),sla_values=sm,active=tuple(u for u,_ in active),performance=float(sm[3]),time=t*self.cfg.window_seconds)
        self.records.append(row); self.last=row; self.protected=np.array([False,False,False,t%18 in (0,1),t%12==0, t%18==0,False,False]); self.t+=1
        return row

def generate(spec,cfg):
    env=HybridEnv(spec,cfg)
    for _ in range(cfg.steps): env.step()
    keys=('x','logs','adj','context','sla','anomaly','fail','risk','breach','sla_values','performance','time')
    return {k:np.stack([r[k] for r in env.records]) for k in keys}|{'spec':spec}
