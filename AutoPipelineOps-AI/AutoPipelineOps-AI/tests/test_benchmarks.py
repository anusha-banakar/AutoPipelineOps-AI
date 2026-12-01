"""Tiny generated fixtures validate formats only; never research dataset results."""
from pathlib import Path
import numpy as np
import pandas as pd
from autopipelineops.benchmarks import load_hdfs,load_bgl,load_alibaba,case_data,template_id

def test_hdfs(tmp_path):
    log=tmp_path/'HDFS.log'; log.write_text('081109 203518 143 INFO dfs.DataNode: Receiving block blk_123 from 1.2.3.4\n081109 203519 143 WARN dfs.DataNode: Failed blk_-456\n'); labels=tmp_path/'anomaly_label.csv'; labels.write_text('BlockId,Label\nblk_123,Normal\nblk_-456,Anomaly\n'); x,y,ids=load_hdfs(log,labels); assert x.shape==(2,64) and y.sum()==1; assert template_id('error blk_123')==template_id('error blk_456')

def test_bgl(tmp_path):
    p=tmp_path/'BGL.log'; p.write_text(''.join(f'{"ALERT" if i==4 else "-"} 111111 2005.01.01 R1 2005-01-01-00.00.00 R1 RAS KERNEL INFO message {i}\n' for i in range(128))); x,y,ids=load_bgl(p); assert x.shape==(2,64) and y.tolist()==[1,0]

def test_alibaba(tmp_path):
    p=tmp_path/'batch_task.csv'; p.write_text('M1,3,j1,1,Failed,100,140,100,20\nM2_1,4,j2,1,Terminated,150,200,100,25\nM3,3,j3,1,Failed,100,900,100,20\n'); x,y,groups,df=load_alibaba(p,horizon=300); assert x.shape==(3,6) and y.tolist()==[1,0,0]; assert set(groups)=={'j1','j2','j3'}

def test_rcaeval_csv(tmp_path):
    path=tmp_path/'re2ob_frontend_cpu_1'; path.mkdir(); (path/'inject_time.txt').write_text('1000'); times=np.arange(950,1051,5); pd.DataFrame({'time':times,'frontend_cpu':np.where(times>=1000,3.,.5),'backend_cpu':np.where(times>=1010,1.,.5)}).to_csv(path/'metrics.csv',index=False); pd.DataFrame({'timestamp':[990,1005],'container_name':['frontend']*2,'message':['normal','error timeout']}).to_csv(path/'logs.csv',index=False); pd.DataFrame({'time':[990,995,1010,1015],'traceID':['1','1','2','2'],'spanID':['a','b','c','d'],'parentSpanID':['','a','','c'],'serviceName':['frontend','backend','frontend','backend'],'duration':[10,5,100,50]}).to_csv(path/'traces.csv',index=False); x,sv,gt=case_data(path,'frontend',45); assert gt=='frontend' and set(sv)=={'frontend','backend'} and x.shape==(2,14); assert np.isfinite(x).all()
