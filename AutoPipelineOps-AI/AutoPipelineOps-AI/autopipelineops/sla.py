"""SLA directionality, risk, utility and validation (Equations 72–79)."""
import numpy as np
from .simulator import violations

def sla_health(values,forecast,criticality=None,urgency=0.):
    v=violations(values); f=np.clip(np.asarray(forecast),0,1); w=np.ones(len(f))/len(f) if criticality is None else np.asarray(criticality)/np.sum(criticality); pf=float(1-np.prod(1-w*f)); observed=float(np.mean(np.clip(v,0,2))); health=float(np.clip(1-(.65*observed+.25*pf+.10*max(0,urgency)),0,1)); risk=float(np.clip(.4*(1-health)+.3*pf+.3*observed,0,1)); return dict(health=health,forecast=pf,observed_risk=observed,intervention_risk=risk,violations=v,compliant=bool(np.all(v<=1e-6)))

def effectiveness(before,after,cost):
    # relative reduction, bounded for stable reward learning
    def red(a,b): return np.clip((a-b)/(abs(a)+.05),-1,1)
    return float(.25*red(before[0],after[0])+.2*red(before[1],after[1])+.35*red(before[2],after[2])+.2*np.clip(after[3]-before[3],-1,1)-.1*cost)

def sustained(records,safe_risk,signature_flags):
    return bool(records and len(records)==len(signature_flags) and all(r['risk']<safe_risk and r.get('intervention_risk',r['risk'])<safe_risk for r in records) and not any(signature_flags))
