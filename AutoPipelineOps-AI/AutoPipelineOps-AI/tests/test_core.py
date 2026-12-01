from dataclasses import replace
import numpy as np
import torch
from autopipelineops.config import Config,seed_all
from autopipelineops.simulator import make_specs,split_specs,generate,HybridEnv,Spec,violations,ACTIONS,UNSEEN
from autopipelineops.data import Normalizer,WindowDataset,future_targets
from autopipelineops.models import FailureAnalytics,joint_loss
from autopipelineops.training import alerts,predict_run
from autopipelineops.diagnosis import DiagnosticEngine,onset_history,graph_at
from autopipelineops.recovery import Policy,Transition,state_vector
from autopipelineops.sla import sustained,sla_health
from autopipelineops.evaluation import paired_stats
import pandas as pd

def test_split_exact_and_unseen_isolation():
    c=Config(known_incidents=4400,unseen_incidents=360,normal_incidents=0); s=make_specs(c); d=split_specs(s,0); assert [len(d[k]) for k in ('train','val','test','unseen')]==[2640,880,880,360]; ids=[x.run_id for seq in d.values() for x in seq]; assert len(set(ids))==4760; assert not any(x.fault in UNSEEN for k in ('train','val','test') for x in d[k]); assert all(x.fault in UNSEEN for x in d['unseen']); assert any(x.secondary=='cpu_saturation' for x in s if x.fault=='compound'); assert any(x.secondary=='task_crash' for x in s if x.fault=='compound')

def test_deterministic_and_no_action_ground_truth():
    cfg=Config(); spec=Spec('a',42,'schema_drift',.9,1,0,0,16,(3,)); a=generate(spec,cfg); b=generate(spec,cfg); np.testing.assert_array_equal(a['x'],b['x']); assert not a['anomaly'][:16].any(); assert a['anomaly'][16,3]; assert a['x'].shape==(cfg.steps,8,13); assert a['context'].shape[-1]==11

def test_action_has_mechanistic_effect_and_mask():
    cfg=Config(); spec=Spec('a',42,'task_crash',.9,1,0,0,16,(3,)); e=HybridEnv(spec,cfg)
    for _ in range(18): e.step()
    assert e.active()==[(3,'task_crash')]; e.protected[3]=True; assert not e.action(3,ACTIONS.index('restart'))[0]; e.protected[3]=False; assert e.action(3,ACTIONS.index('restart'))[0]; assert e.active()==[]; assert e.cost>0

def test_sla_direction_and_strict_validation():
    assert (violations([1,2,.01,.9,.99])==0).all(); assert violations([3,2,.01,.3,.8])[[0,3,4]].min()>0; assert sustained([{'risk':.1,'intervention_risk':.15}]*3,.2,[False]*3); assert not sustained([{'risk':.1,'intervention_risk':.25}]*3,.2,[False]*3); assert not sustained([{'risk':.1}]*3,.2,[False,True,False]); h=sla_health([1,2,.01,.9,.99],[.1,.2]); assert h['compliant']

def test_normalization_and_future_targets():
    c=Config(); r=generate(make_specs(c)[0],c); n=Normalizer().fit([r]); x=r['x'][0].copy(); x[0,0]=np.nan; z=n.transform(x); assert z.shape==(8,26) and z[0,13]==1 and np.isfinite(z).all(); a,b,m,s,v=future_targets(r,c.horizon); assert a.shape==r['fail'].shape and not v[-c.horizon:].any(); assert (b[m]>0).all()

def test_model_forward_backward_and_alert_debounce():
    seed_all(0); c=Config(); r=generate(make_specs(c)[0],c); norm=Normalizer().fit([r]); ds=WindowDataset([r],norm,c); sample=ds[0]; b={k:torch.as_tensor(v).unsqueeze(0) for k,v in sample.items()}; model=FailureAnalytics(c); o=model(b,update_centers=True); loss=joint_loss(o,b); loss.backward(); assert torch.isfinite(loss); assert o['fail'].shape==(1,8); assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()); p={'score':np.array([[2.],[.2],[2.],[2.]]),'groups':np.zeros((4,1),int)}; np.testing.assert_array_equal(alerts(p,np.ones(9)).ravel(),[False,False,False,True])

def test_diagnosis_paths_and_candidate_scope():
    cfg=Config(); g=np.zeros((3,3)); g[0,1]=.9; g[1,2]=.9; p={'temporal':np.ones((4,3,32)),'z':np.ones((4,3,32)),'log':np.ones((4,3,32)),'score':np.ones((4,3)),'groups':np.zeros((4,3),int),'fail':np.ones((4,3))*.5,'ttf':np.ones((4,3)),'sla':np.ones((4,3))*.3}; d=DiagnosticEngine(cfg); result=d.rank(p,g,3,[2],np.array([0,1,2]),np.ones(9)); assert set(x['node'] for x in result)=={0,1,2}; assert abs(sum(x['confidence'] for x in result)-1)<1e-6; assert all(graph_at(g).has_edge(a,b) for row in result for a,b in zip(row['path'],row['path'][1:]))

def test_policy_safe_td_and_supported_action():
    c=Config(); p=Policy(c,torch.device('cpu')); s=np.zeros(26,np.float32); m=np.zeros(len(ACTIONS),bool); m[1]=m[14]=True; p.add(Transition(s,1,np.array([1,.5,.1,.2,.1,0],np.float32),.5,s,m,True)); assert p.fit(2); assert p.choose(s,m,np.zeros(len(ACTIONS)))==1; m[1]=False; assert p.choose(s,m,np.zeros(len(ACTIONS)))==14

def test_paired_statistics():
    df=pd.DataFrame({'method':['full']*3+['other']*3,'seed':[0,1,2]*2,'f1':[.8,.85,.9,.7,.8,.81]}); s=paired_stats(df); assert len(s)==1 and 0<=s.p_holm.iloc[0]<=1
