from dataclasses import dataclass, asdict
from pathlib import Path
import random, json
import numpy as np
import torch
import yaml

@dataclass
class Config:
    seed: int=0; trials: int=1; known_incidents: int=70; unseen_incidents: int=9; normal_incidents: int=15
    steps: int=72; window_seconds: int=5; history: int=8; horizon: int=8; validation_horizon: int=5; train_stride: int=4
    hidden: int=32; latent: int=12; heads: int=4; batch_size: int=32; epochs: int=2; patience: int=5; lr: float=.001
    quantile: float=.97; confidence: float=.70; policy_epochs: int=4; online_incidents: int=5; policy_lr: float=.002
    safe_risk: float=.2; max_attempts: int=4; cooldown: int=3; search_depth: int=4; beam: int=5; risk_trigger: float=.55; threads: int=2
    model_variant: str='full'; rca_variant: str='full'; policy_variant: str='full'
    beta: tuple=(.18,.12,.15,.17,.12,.10,.16)
    theta: tuple=(1.,1.,.30,.25,.25,.35)
    def validate(self):
        if self.known_incidents<14 or self.steps < self.history+self.horizon+self.validation_horizon+10: raise ValueError('Insufficient incidents or steps')
        if self.hidden%self.heads or not 0<self.quantile<1 or not 0<self.confidence<=1: raise ValueError('Invalid configuration')
        if min(self.batch_size,self.epochs,self.threads,self.trials,self.train_stride,self.policy_epochs,self.history,self.horizon,self.validation_horizon)<1: raise ValueError('Positive counts required')
        if len(self.beta)!=7 or len(self.theta)!=6: raise ValueError('Bad utility weights')
        return self

def load_config(path=None, **kw):
    d=yaml.safe_load(Path(path).read_text()) if path else {}
    return Config(**(d|{k:v for k,v in kw.items() if v is not None})).validate()

def seed_all(seed, threads=2):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(threads)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def device_for(name='auto'):
    if name=='auto': return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
    return torch.device(name)

def dump_json(path, data):
    def default(x):
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,Path): return str(x)
        raise TypeError(type(x))
    def clean(x):
        if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple,np.ndarray)): return [clean(v) for v in x]
        if isinstance(x,(float,np.floating)) and not np.isfinite(x): return None
        return x
    Path(path).write_text(json.dumps(clean(data),default=default,indent=2,allow_nan=False)+'\n')
