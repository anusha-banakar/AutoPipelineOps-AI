"""Restore a locally generated, trusted checkpoint for reproducible replay."""
from pathlib import Path
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from .config import Config,device_for
from .data import Normalizer
from .models import FailureAnalytics
from .diagnosis import DiagnosticEngine
from .recovery import Policy
from .simulator import LOG_VOCAB

def load_checkpoint(path,device='auto'):
    dev=device_for(device); d=torch.load(Path(path),map_location=dev,weights_only=True); cfg=Config(**d['config']).validate(); model=FailureAnalytics(cfg,vocab=len(LOG_VOCAB)).to(dev); model.load_state_dict(d['model']); model.eval(); norm=Normalizer.from_dict(d['normalizer']); thresholds=np.array(d['thresholds'],np.float32); diag=DiagnosticEngine(cfg); diag.temperature=float(d['temperature']); diag.prototypes={int(k):np.array(v,np.float32) for k,v in d['prototypes'].items()}; diag.memory=[(np.array(a,np.float32),np.array(b,np.float32),c) for a,b,c in d['diagnostic_memory']]
    if d.get('causal_coef') is not None:
        clf=LogisticRegression(); clf.coef_=np.array(d['causal_coef']); clf.intercept_=np.array(d['causal_intercept']); clf.classes_=np.array([0,1]); clf.n_features_in_=clf.coef_.shape[1]; diag.causal=clf
    policy=Policy(cfg,dev); policy.net.load_state_dict(d['policy']); policy.target.load_state_dict(d['policy']); policy.memory=[(np.array(a,np.float32),b,c) for a,b,c in d['action_memory']]; policy.net.eval(); return cfg,model,norm,thresholds,diag,policy,dev
