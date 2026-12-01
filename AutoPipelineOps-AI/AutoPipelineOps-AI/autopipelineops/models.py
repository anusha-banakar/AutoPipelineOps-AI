"""Equations 27–43: TCN–GRU, statistical MLP, log transformer, edge-weighted GAT, VAE and forecasting."""
import torch
from torch import nn
from torch.nn import functional as F
import math

class CausalConv(nn.Module):
    def __init__(self,d,dilation):
        super().__init__(); self.pad=2*dilation; self.conv=nn.Conv1d(d,d,3,dilation=dilation); self.norm=nn.LayerNorm(d)
    def forward(self,x):
        y=self.conv(F.pad(x,(self.pad,0))); return self.norm((x+F.gelu(y)).transpose(1,2)).transpose(1,2)

class TemporalEncoder(nn.Module):
    def __init__(self,fin,d,use_tcn=True):
        super().__init__(); self.proj=nn.Linear(fin,d); self.tcn=nn.Sequential(*[CausalConv(d,k) for k in (1,2,4)]) if use_tcn else nn.Identity(); self.gru=nn.GRU(d,d,2,batch_first=True,dropout=.2)
    def forward(self,x):
        b,n,t,f=x.shape; y=self.proj(x).reshape(b*n,t,-1); y=self.tcn(y.transpose(1,2)).transpose(1,2); return self.gru(y)[0][:,-1].reshape(b,n,-1)

class StatisticalEncoder(nn.Module):
    def __init__(self,fin,d): super().__init__(); self.mlp=nn.Sequential(nn.Linear(fin*11,d),nn.GELU(),nn.Linear(d,d))
    def forward(self,x):
        m=x.mean(2); std=x.std(2,unbiased=False).clamp_min(.01); z=(x-m.unsqueeze(2))/std.unsqueeze(2); time=torch.linspace(-1,1,x.shape[2],device=x.device); slope=(x*time[None,None,:,None]).mean(2)/(time.square().mean()+1e-6); ac=(z[:,:,1:]*z[:,:,:-1]).mean(2) if x.shape[2]>1 else torch.zeros_like(m)
        stats=torch.cat([m,std,x.amin(2),x.amax(2),z.pow(3).mean(2).clamp(-20,20),z.pow(4).mean(2).clamp(0,30),slope,(std/(m.abs()+.1)).clamp(0,20),ac,x[:,:,-1]-x[:,:,0],x[:,:,-1]],-1); return self.mlp(stats)

class LogEncoder(nn.Module):
    def __init__(self,vocab,d,heads,max_len=128):
        super().__init__(); self.embedding=nn.Embedding(vocab,d,padding_idx=0); self.pos=nn.Embedding(max_len,d); self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,heads,d*2,.15,batch_first=True,activation='gelu'),2,enable_nested_tensor=False); self.attn=nn.Linear(d,1)
    def forward(self,ids):
        b,n,l=ids.shape; v=ids.reshape(b*n,l); mask=v==0; allpad=mask.all(-1); mask=mask.clone(); mask[allpad,0]=False; h=self.encoder(self.embedding(v)+self.pos(torch.arange(l,device=v.device))[None,:,:],src_key_padding_mask=mask); w=self.attn(h).squeeze(-1).masked_fill(mask,-1e4).softmax(-1); z=(h*w.unsqueeze(-1)).sum(1); return z.masked_fill(allpad.unsqueeze(-1),0).reshape(b,n,-1)

class GraphAttention(nn.Module):
    def __init__(self,d,heads):
        super().__init__(); self.heads=heads; self.d=d//heads; self.proj=nn.Linear(d,d,bias=False); self.self_proj=nn.Linear(d,d); self.a=nn.Parameter(torch.randn(2,heads,self.d)*.1); self.norm=nn.LayerNorm(d)
    def forward(self,h,adj):
        b,n,d=h.shape; v=self.proj(h).reshape(b,n,self.heads,self.d); s=(v*self.a[0]).sum(-1); t=(v*self.a[1]).sum(-1); w=torch.maximum(adj,adj.transpose(-1,-2)); w=w+torch.eye(n,device=h.device)[None,:,:]; logits=F.leaky_relu(s[:,:,None,:]+t[:,None,:,:],.2)*w.unsqueeze(-1); alpha=logits.masked_fill(w.unsqueeze(-1)<=0,-1e4).softmax(2); agg=torch.einsum('bijh,bjhd->bihd',alpha,v).reshape(b,n,d); return self.norm(F.gelu(self.self_proj(h)+agg)+h)

class FailureAnalytics(nn.Module):
    def __init__(self,cfg,fin=26,vocab=12,context_dim=11,sla_dim=5):
        super().__init__(); d=cfg.hidden; self.variant=cfg.model_variant; self.temporal=TemporalEncoder(fin,d,self.variant!='gru'); self.stats=StatisticalEncoder(fin,d); self.logs=LogEncoder(vocab,d,cfg.heads); self.node=nn.Linear(d*3,d); self.graph=nn.ModuleList([GraphAttention(d,cfg.heads) for _ in range(2)]); self.fuse=nn.Sequential(nn.Linear(d+context_dim+sla_dim,d),nn.LayerNorm(d)); self.mu=nn.Linear(d,cfg.latent); self.lv=nn.Linear(d,cfg.latent); self.decoder=nn.Sequential(nn.Linear(cfg.latent,d),nn.GELU(),nn.Linear(d,d)); self.ano_head=nn.Linear(d+1,1); self.fail=nn.Linear(d+1,1); self.ttf=nn.Linear(d,1); self.sla_head=nn.Linear(d+2,1); self.register_buffer('centers',torch.zeros(9,d)); self.register_buffer('center_counts',torch.zeros(9)); self.register_buffer('score_scale',torch.ones(3))
    @staticmethod
    def groups(c): return c[...,:3].argmax(-1)*3+c[...,4:7].argmax(-1)
    def encode(self,b):
        t=self.temporal(b['x']); s=self.stats(b['x']) if self.variant not in ('gru','tcn_gru') else torch.zeros_like(t); l=self.logs(b['logs']) if self.variant not in ('gru','tcn_gru') else torch.zeros_like(t); h=self.node(torch.cat([t,s,l],-1))
        if self.variant not in ('gru','tcn_gru','no_gat'):
            for g in self.graph: h=g(h,b['adj'])
        return self.fuse(torch.cat([h,b['context'],b['sla']],-1)),t,l
    def forward(self,b,update_centers=False):
        z,t,l=self.encode(b); groups=self.groups(b['context']);
        if update_centers:
            with torch.no_grad():
                for g in groups.unique():
                    mask=(groups==g)&(b['anomaly']==0)
                    if mask.any():
                        mean=z[mask].mean(0); self.centers[g].lerp_(mean,.1 if self.center_counts[g]>0 else 1.); self.center_counts[g]+=mask.sum()
        mu=self.mu(z); lv=self.lv(z).clamp(-8,6); latent=mu+torch.randn_like(mu)*torch.exp(.5*lv) if self.training else mu; rec=self.decoder(latent); rec_error=(rec-z.detach()).square().mean(-1); kl=-.5*(1+lv-mu.square()-lv.exp()).mean(-1); center=self.centers[groups]; ctx=(1-F.cosine_similarity(z,center,dim=-1)).masked_fill(self.center_counts[groups]==0,0); components=torch.stack([rec_error,kl,ctx],-1); score=(components/self.score_scale.clamp_min(.01)*z.new_tensor([.65,.15,.20])).sum(-1); aug=torch.cat([z,score.unsqueeze(-1)],-1); ano=self.ano_head(aug).squeeze(-1); fail=self.fail(aug).squeeze(-1); ttf=F.softplus(self.ttf(z).squeeze(-1)); sla=self.sla_head(torch.cat([z,fail.sigmoid().unsqueeze(-1),ttf.unsqueeze(-1)],-1)).squeeze(-1)
        return dict(z=z,temporal=t,log=l,score=score,components=components,rec=rec_error,kl=kl,ano=ano,fail=fail,ttf=ttf,sla=sla,groups=groups)

def joint_loss(o,b):
    normal=b['anomaly']==0; reconstruction=((o['rec']+.1*o['kl'])[normal].mean() if normal.any() else o['rec'].sum()*0); time=F.smooth_l1_loss(o['ttf'][b['ttf_mask'].bool()],b['ttf'][b['ttf_mask'].bool()]) if b['ttf_mask'].any() else o['ttf'].sum()*0
    # Labelled anomaly head plus score discrimination connects the reconstruction score to anomaly supervision.
    ano=F.binary_cross_entropy_with_logits(o['ano'],b['anomaly'])+.1*F.binary_cross_entropy_with_logits(o['score']-1,b['anomaly']); fail=F.binary_cross_entropy_with_logits(o['fail'],b['fail']); sla=F.binary_cross_entropy_with_logits(o['sla'],b['sla_y']); return .30*reconstruction+.25*ano+.20*fail+.10*time+.15*sla
