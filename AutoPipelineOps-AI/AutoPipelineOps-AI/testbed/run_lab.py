"""Execute real local HTTP requests and a guarded recovery demonstration.
The default controller is a simple rule-based test harness, not a reproduction of the paper's physical testbed.
"""
from pathlib import Path
import argparse, json, os, time, sys, subprocess, socket, secrets
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError

ROLES=('source','processor','sink')
def req(url,body=None,token=None):
    headers={'Content-Type':'application/json'}
    if token: headers['X-Lab-Token']=token
    r=Request(url,data=json.dumps(body).encode() if body is not None else None,headers=headers); start=time.perf_counter()
    try:
        with urlopen(r,timeout=3) as f: code=f.status; obj=json.load(f)
    except HTTPError as e: code=e.code; obj=json.loads(e.read() or b'{}')
    except (URLError,TimeoutError,ConnectionError): code=0; obj={'error':'connection failed'}
    return code,obj,(time.perf_counter()-start)*1000

def run(urls,token,out,mode='error',cycles=14,inject_at=4,latency_sla_ms=150,validation=3):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rows=[]; events=[]; traces=[]; logs=[]; detection=None; recovered=None; streak=0; action=None
    for i in range(cycles):
        if i==inject_at:
            code,_,_=req(urls[1]+'/fault',{'mode':mode,'delay_ms':400},token); assert code==200, 'Injection failed'; events.append({'cycle':i,'event':'lab_fault_injected','ground_truth_component':'processor','mode':mode})
        trace_id=secrets.token_hex(8); payload={'n':16}; failed=None; total=0; start=time.perf_counter(); received=0
        for j,role in enumerate(ROLES):
            ts=time.time(); code,body,dur=req(urls[j]+'/process',payload); total+=dur; ok=code==200; span={'cycle':i,'timestamp':ts,'trace_id':trace_id,'span_id':f'{trace_id}-{j}','parent_span_id':f'{trace_id}-{j-1}' if j else None,'component':role,'duration_ms':dur,'status_code':code}; traces.append(span); logs.append({'cycle':i,'timestamp':ts,'component':role,'severity':'INFO' if ok else 'ERROR','message':'operation completed' if ok else body.get('error','request failed')}); rows.append({'cycle':i,'timestamp':ts,'component':role,'latency_ms':dur,'request_success':int(ok),'records':body.get('count',0),'cpu_ms':body.get('cpu_ms'),'trace_id':trace_id})
            if not ok or dur>latency_sla_ms:
                if failed is None: failed=j
            if not ok: break
            payload={'values':body['values']}; received=body.get('count',0)
        total=(time.perf_counter()-start)*1000; expected=[((k*17+3)%97)*2+1 for k in range(16)]; correct=bool('values' in payload and payload['values']==expected and j==2 and code==200); compliant=bool(correct and total<=latency_sla_ms); events.append({'cycle':i,'event':'sla_observation','latency_ms':total,'compliant':compliant,'received_records':received,'data_correct':correct})
        # Diagnosis uses measured first failing/slow span, not the injection label.
        if failed is not None and action is None:
            detection=i; role=ROLES[failed]; ac,_,d=req(urls[failed]+'/recover',{},token); action={'cycle':i,'action':'approved_service_reset','candidate':role,'accepted':ac==200,'duration_ms':d}; events.append(action)
        elif action is not None:
            streak=streak+1 if compliant else 0
            if streak>=validation and recovered is None: recovered=i
        time.sleep(.03)
    for name,data in [('metrics',rows),('logs',logs),('traces',traces),('events',events)]:
        with (out/f'{name}.jsonl').open('w') as f:
            for r in data: f.write(json.dumps(r)+'\n')
    summary={'environment':'isolated real HTTP process lab, NOT physical hybrid manuscript testbed','controller':'rule-based approved reset','fault':mode,'injection_cycle':inject_at,'detection_cycle':detection,'recovery_confirmed_cycle':recovered,'success':recovered is not None,'selected_action':action,'cycles':cycles,'validation_cycles':validation,'sla_latency_ms':latency_sla_ms,'observed_sla_compliance':sum(x.get('compliant',False) for x in events if x.get('event')=='sla_observation')/cycles}; (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary,indent=2)); return summary

def port():
    with socket.socket() as s: s.bind(('127.0.0.1',0)); return s.getsockname()[1]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--local',action='store_true'); p.add_argument('--out',default='results/http_lab'); p.add_argument('--fault',choices=['error','delay'],default='error'); args=p.parse_args(); children=[]; token=os.getenv('LAB_TOKEN'); urls=[f'http://127.0.0.1:{n}' for n in (18081,18082,18083)]
    try:
        if args.local:
            token=secrets.token_hex(16); ports=[port() for _ in ROLES]; urls=[f'http://127.0.0.1:{n}' for n in ports];
            for role,n in zip(ROLES,ports): children.append(subprocess.Popen([sys.executable,str(Path(__file__).with_name('service.py')),'--role',role,'--port',str(n)],env={**os.environ,'LAB_TOKEN':token},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL))
            for u in urls:
                for _ in range(100):
                    if req(u+'/health')[0]==200: break
                    time.sleep(.05)
                else: raise RuntimeError('Service did not start')
        if not token: raise SystemExit('Set LAB_TOKEN to the Docker lab token, or use --local')
        run(urls,token,args.out,args.fault)
    finally:
        for c in children: c.terminate()
        for c in children: c.wait(timeout=5)
if __name__=='__main__': main()
