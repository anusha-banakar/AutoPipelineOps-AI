"""Equations 58–86: masked action selection, outcome learning, history prior and TD refinement.
The executor is intentionally sandboxed; it does not run arbitrary shell commands.
"""
from dataclasses import dataclass
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .simulator import HybridEnv,ACTIONS,REVERSIBLE,NAMES
from .training import predict_live,alerts
from .diagnosis import onset_history,sim
from .sla import sla_health,effectiveness,sustained

class ActionValue(nn.Module):
    def __init__(self,dim=26,hidden=64):
        super().__init__(); self.net=nn.Sequential(nn.Linear(dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU()); self.outcomes=nn.Linear(hidden,len(ACTIONS)*6); self.residual=nn.Linear(hidden,len(ACTIONS));
    def forward(self,state):
        h=self.net(state); return self.outcomes(h).reshape(*state.shape[:-1],len(ACTIONS),6).sigmoid(),self.residual(h)

@dataclass
class Transition:
    state: np.ndarray; action:int; outcome:np.ndarray; reward:float; next_state:np.ndarray; next_mask:np.ndarray; done:bool

class Policy:
    def __init__(self,cfg,device):
        self.cfg=cfg; self.device=device; self.net=ActionValue().to(device); self.target=ActionValue().to(device); self.target.load_state_dict(self.net.state_dict()); self.opt=torch.optim.AdamW(self.net.parameters(),lr=cfg.policy_lr); self.replay=[]; self.memory=[]; self.rng=np.random.default_rng(cfg.seed+202); self.updates=0
    def utility(self,out,residual):
        if self.cfg.policy_variant=='no_sla': w=out.new_tensor([1,0,-.3,-.25,-.25,-.35])
        else: w=out.new_tensor(self.cfg.theta)*out.new_tensor([1,1,-1,-1,-1,-1])
        return (out*w).sum(-1)+.25*residual
    @torch.no_grad()
    def scores(self,state,mask,counts):
        out,res=self.net(torch.as_tensor(state,device=self.device)); q=self.utility(out,res).cpu().numpy(); prior=np.full(len(ACTIONS),.2); weight=np.ones(len(ACTIONS))
        if self.cfg.policy_variant=='dqn': q=res.cpu().numpy()
        elif self.cfg.policy_variant=='no_learning': q=out.cpu().numpy()[:,0]*0 # fallback rules below
        elif self.memory:
            similar=sorted(((sim(state,s),a,success) for s,a,success in self.memory),key=lambda x:x[0],reverse=True)[:15]
            for similarity,a,success in similar: prior[a]+=similarity*success; weight[a]+=similarity
            q+=.08*np.log(prior/weight+1e-5)
        q-=.10*counts; return np.where(mask,q,-np.inf)
    def choose(self,state,mask,counts,explore=False):
        feasible=np.flatnonzero(mask); actionable=feasible[(feasible!=0)&(feasible!=14)]
        if explore and len(actionable): return int(self.rng.choice(actionable))
        if not len(actionable): return 14
        if self.cfg.policy_variant=='no_learning':
            # Fixed utility comparator: no learned parameters, memory, or feedback.
            cpu,mem,disk,q,lat,thr,err,fresh,bad,retry,avail=state[:11]; pressure=float(np.clip(max(cpu,mem,disk,q),0,1)); network=float(np.clip(err+lat/2+retry/3,0,1)); data=float(np.clip(bad*2,0,1)); downtime=float(np.clip(1-avail,0,1)); success=np.array([0,network,downtime, max(downtime,pressure),network,pressure,max(data,pressure*.4),data,network,max(downtime,data),downtime,max(downtime,retry),data,max(pressure,network),0],dtype=float)
            costs=np.array([0,.02,.10,.18,.04,.20,.05,.10,.14,.16,.23,.06,.12,.10,0]); qv=success-.35*costs-.10*counts; return int(actionable[np.argmax(qv[actionable])])
        if self.cfg.policy_variant=='rule':
            # Rule-based comparator uses observed symptoms, never injected labels.
            cpu,mem,disk,q,lat,thr,err,fresh,bad,retry,avail=state[:11]; preferred=([7,12,9] if bad>.08 else [5,8,9] if max(cpu,mem,disk,q)>.8 else [4,1,2] if err>.08 else [2,10,9] if avail<.8 else [1,5,4,11]); return next((a for a in preferred if mask[a] and counts[a]<2),14)
        # Escalation is a safety fallback, not an untrained reward-maximizing action.
        # Restrict greedy inference to actions supported by training experience when available.
        supported={tr.action for tr in self.replay}|{a for _,a,_ in self.memory}
        choices=np.array([a for a in actionable if a in supported],dtype=int)
        if not len(choices): return 14
        values=self.scores(state,mask,counts); return int(choices[np.argmax(values[choices])])
    def add(self,tr): self.replay.append(tr); self.memory.append((tr.state.copy(),tr.action,float(tr.outcome[0])))
    def fit(self,epochs=1,batch=64):
        if not self.replay or self.cfg.policy_variant in ('rule','no_learning'): return []
        hist=[]
        for _ in range(epochs):
            for inds in np.array_split(self.rng.permutation(len(self.replay)),max(1,int(np.ceil(len(self.replay)/batch)))):
                r=[self.replay[int(i)] for i in inds]; s=torch.as_tensor(np.stack([x.state for x in r]),device=self.device); a=torch.tensor([x.action for x in r],device=self.device); outcome=torch.as_tensor(np.stack([x.outcome for x in r]),device=self.device); rew=torch.tensor([x.reward for x in r],device=self.device,dtype=torch.float32); ns=torch.as_tensor(np.stack([x.next_state for x in r]),device=self.device); mask=torch.as_tensor(np.stack([x.next_mask for x in r]),device=self.device); done=torch.tensor([x.done for x in r],device=self.device,dtype=torch.float32); ii=torch.arange(len(r),device=self.device); o,res=self.net(s); q=self.utility(o,res); q=res if self.cfg.policy_variant=='dqn' else q
                with torch.no_grad():
                    no,nr=self.target(ns); nq=nr if self.cfg.policy_variant=='dqn' else self.utility(no,nr); target=rew+.95*(1-done)*nq.masked_fill(~mask,-1e5).max(-1).values
                loss=F.smooth_l1_loss(q[ii,a],target)
                if self.cfg.policy_variant!='dqn': loss+=F.smooth_l1_loss(o[ii,a],outcome)
                self.opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(self.net.parameters(),5); self.opt.step(); self.updates+=1; hist.append(loss.item())
                if self.updates%10==0: self.target.load_state_dict(self.net.state_dict())
        self.target.load_state_dict(self.net.state_dict()); return hist

def state_vector(row,p,node,confidence,attempts):
    x=row['x'][node].copy(); x[4]/=5; x[7]/=5; x[9]/=10; x[11]/=5000; x[12]/=10; x[3]/=5
    # 13 metrics + score, failure, SLA, TTF, confidence, measured risk, performance, attempt + 5 SLA ratios.
    return np.clip(np.r_[x,p['score'][node],p['fail'][node],p['sla'][node],p['ttf'][node],confidence,row['risk'],row['performance'],attempts/6,row['sla'][node]],-10,10).astype('float32')

def snapshot_score(row,p): return (float(np.mean(p['score'])),float(np.mean(p['fail'])),row['risk'],row['performance'])

def rollout(spec,cfg,model,norm,thresholds,diagnoser,policy,device,learn=False,explore=False,precomputed=None):
    env=HybridEnv(spec,cfg); predictions=[]; alarm_history=[]; counts=np.zeros(len(ACTIONS)); action_rows=[]; timeline=[]; first_detection=None; confirmed=None; pending=None; confidence=0.; current_node=0; last_action=-100; first_rank=[]; last_risk=0.; transitions=[]; prior_raw=None; signature=[]; breached_after_warning=False; warned_at=None; initial_cost=0.; completed=False; pre=precomputed
    # Replay no-action predictions until first actual action, then causal live inference.
    changed=False
    for t in range(cfg.steps):
        row=env.step(); p={k:v[t] for k,v in pre.items()} if pre is not None and not changed else predict_live(model,env.records,norm,cfg,device)
        predictions.append(p); raw=p['score']>thresholds[p['groups']]; aa=raw & prior_raw if prior_raw is not None else np.zeros_like(raw); prior_raw=raw; alarm_history.append(aa)
        h=sla_health(row['sla_values'],p['sla']); risk=h['intervention_risk']; row['intervention_risk']=risk; last_risk=risk
        if t>=cfg.history-1 and warned_at is None and h['forecast']>=cfg.risk_trigger: warned_at=t
        if warned_at is not None and t>warned_at and t<=warned_at+cfg.horizon: breached_after_warning|=row['breach']
        if t>=cfg.history-1 and first_detection is None and aa.any(): first_detection=t
        signature.append(bool(aa[current_node]) if pending or action_rows else bool(aa.any()))
        timeline.append(dict(step=t,time_s=row['time'],risk=row['risk'],intervention_risk=risk,forecast=h['forecast'],compliant=h['compliant'],alerts=int(aa.sum()),performance=row['performance'],cost=env.cost,active_faults=len(row['active'])))
        # Verify each completed plan on a fixed observation horizon. The policy sees measured health, not labels.
        if pending and t-pending['step']>=cfg.validation_horizon:
            a=pending['action']; node=pending['node']; post=env.records[-cfg.validation_horizon:]; flags=[bool(x[node]) for x in alarm_history[-cfg.validation_horizon:]]; success=sustained(post,cfg.safe_risk,flags); eff=effectiveness(pending['before'],snapshot_score(row,p),pending['cost']); delta=float(pending['before'][2]-row['risk']); recurrence=bool(any(flags)); reward=float(np.clip(eff+.5*delta-.2*pending['cost']-.1*cfg.validation_horizon/12-.3*recurrence,-2,2)); ns=state_vector(row,p,node,confidence,len(action_rows)); nm=env.feasible(node); nm[0]=False; nm[14]=True; nm &= counts<2; nm[14]=True;
            if confidence<cfg.confidence: nm &= np.array([i in REVERSIBLE for i in range(len(ACTIONS))]); nm[14]=True
            outcome=np.array([success,np.clip(delta,0,1),np.clip(pending['cost'],0,1),min(1,cfg.validation_horizon/12),pending['disruption'],recurrence],np.float32); tr=Transition(pending['state'],a,outcome,reward,ns,nm,success or len(action_rows)>=cfg.max_attempts); transitions.append(tr); action_rows[-1].update(success=bool(success),reward=reward,effectiveness=eff,post_risk=row['risk'],recurrence=recurrence,validation_step=t)
            if learn: policy.add(tr)
            if success: confirmed=t; completed=True
            elif pending.get('snapshot') is not None and row['risk']>pending['before'][2]+.10:
                # Restore control-plane configuration only (not simulated consumed data or elapsed time).
                graph,scale,isolated=pending['snapshot']; env.graph=graph; env.capscale=scale; env.isolated=isolated; action_rows[-1]['rollback']=True
            pending=None
        if completed:
            # Rearm after a fresh alert; never condition this decision on ground-truth injection.
            if aa.any() and (not alarm_history[-2].any() or row['risk']>=cfg.safe_risk) and t-last_action>=cfg.validation_horizon: completed=False
            else: continue
        if pending or t<cfg.history-1 or t+cfg.validation_horizon>=cfg.steps or len(action_rows)>=cfg.max_attempts or t-last_action<cfg.cooldown: continue
        if not aa.any() and risk<cfg.risk_trigger: continue
        if first_detection is None: first_detection=t
        pp={k:np.stack([x[k] for x in predictions]) for k in p}; aaa=np.stack(alarm_history); affected=np.flatnonzero(aa) if aa.any() else np.flatnonzero(p['sla']>=np.max(p['sla'])-1e-6); ranking=diagnoser.rank(pp,row['adj'],t,affected,onset_history(aaa,t),thresholds,model,device,row['context'])
        if not ranking: continue
        if not first_rank: first_rank=ranking
        current_node=ranking[0]['node']; confidence=ranking[0]['confidence']; m=env.feasible(current_node); m[0]=False
        if confidence<cfg.confidence:
            m &= np.array([i in REVERSIBLE for i in range(len(ACTIONS))]); m[14]=True
        m &= counts<2; m[14]=True; state=state_vector(row,p,current_node,confidence,len(action_rows)); a=policy.choose(state,m,counts,explore)
        counts[a]+=1; last_action=t
        if a==14: action_rows.append(dict(step=t,node=NAMES[current_node],node_id=current_node,action=ACTIONS[a],confidence=confidence,escalated=True,success=False,cost=0.,rollback=False)); break
        snapshot=(env.graph.copy(),env.capscale.copy(),env.isolated.copy()); ok,cost,disruption=env.action(current_node,a); changed|=ok; action_rows.append(dict(step=t,node=NAMES[current_node],node_id=current_node,action=ACTIONS[a],confidence=confidence,accepted=ok,cost=cost,rollback=False,pre_risk=row['risk'])); pending=dict(step=t,node=current_node,action=a,state=state,before=snapshot_score(row,p),cost=cost,disruption=disruption,snapshot=snapshot)
    # An escalation is a terminal policy decision, but the environment is still observed.
    while env.t<cfg.steps:
        row=env.step(); timeline.append(dict(step=env.t-1,time_s=row['time'],risk=row['risk'],compliant=not row['breach'],performance=row['performance'],cost=env.cost,active_faults=len(row['active']))); 
        if warned_at is not None and warned_at<env.t-1<=warned_at+cfg.horizon: breached_after_warning|=row['breach']
    # Evaluator alone uses injected ground truth; a pre-fault "recovery" cannot count as success.
    post_onset_success=[a for a in action_rows if a['step']>=spec.onset and a.get('success',False)]
    valid_recovery=bool(not spec.normal and post_onset_success); confirmed=post_onset_success[0]['validation_step'] if valid_recovery else None
    detected_steps=[i for i,a in enumerate(alarm_history) if i>=spec.onset and a.any()]; eval_detection=min(detected_steps+[a['step'] for a in action_rows if a['step']>=spec.onset],default=None)
    later_recurrence=bool(valid_recovery and any(r['active'] for r in env.records[confirmed+1:]) and not env.records[confirmed]['active']); post=env.records[-1]; return dict(run_id=spec.run_id,fault=spec.fault,normal=spec.normal,severity=spec.severity,mode=spec.mode,topology=spec.topology,workload=spec.workload,first_detection=eval_detection if not spec.normal else first_detection,recovery_step=confirmed,recovery_success=valid_recovery,mttr_s=(confirmed-eval_detection)*cfg.window_seconds if valid_recovery and eval_detection is not None else None,cost=env.cost,disruption=env.disruption,rollback_count=sum(bool(a.get('rollback')) for a in action_rows),recurrence=later_recurrence,post_sla_compliant=not post['breach'],violation_rate=float(np.mean([r['breach'] for r in env.records])),violation_severity=float(np.mean([r['risk'] for r in env.records])),downtime_s=sum(r['sla_values'][-1]<.9 for r in env.records)*cfg.window_seconds,warning=warned_at is not None,warning_step=warned_at,violation_after_warning=breached_after_warning,actions=action_rows,rank=first_rank,timeline=timeline)
