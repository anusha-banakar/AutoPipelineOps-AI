"""Small real HTTP pipeline service for an isolated runtime lab.
No external production adapters, no privileged system commands.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json, os, time, argparse, threading, hashlib
from urllib.parse import urlparse

class Service:
    def __init__(self,role,token): self.role=role; self.token=token; self.fault='none'; self.delay_ms=0; self.lock=threading.Lock(); self.requests=0; self.failures=0
    def process(self,body):
        with self.lock: mode=self.fault; delay=self.delay_ms; self.requests+=1
        start=time.perf_counter(); cpu=time.process_time(); time.sleep(delay/1000)
        if mode=='error':
            with self.lock: self.failures+=1
            return 503,{'error':'temporary processing failure','role':self.role,'latency_ms':(time.perf_counter()-start)*1000}
        if self.role=='source':
            n=int(body.get('n',8)); n=max(1,min(n,1000)); values=[(i*17+3)%97 for i in range(n)]
        else:
            values=body.get('values',[])
            if not isinstance(values,list) or len(values)>1000 or not all(isinstance(x,(int,float)) for x in values): return 400,{'error':'invalid records'}
            if self.role=='processor': values=[x*2+1 for x in values]
        return 200,{'role':self.role,'values':values,'count':len(values),'checksum':hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest(),'latency_ms':(time.perf_counter()-start)*1000,'cpu_ms':(time.process_time()-cpu)*1000}

def handler(svc):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self,code,obj):
            body=json.dumps(obj).encode(); self.send_response(code); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path=='/health': self.send_json(200,{'role':svc.role,'requests':svc.requests,'failures':svc.failures})
            else: self.send_json(404,{'error':'not found'})
        def do_POST(self):
            if not 0<=int(self.headers.get('Content-Length','0'))<=65536: self.send_json(413,{'error':'too large'}); return
            try: body=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))) or b'{}')
            except (ValueError,TypeError): self.send_json(400,{'error':'invalid JSON'}); return
            if self.path=='/process':
                code,obj=svc.process(body); self.send_json(code,obj); return
            if self.path in ('/fault','/recover'):
                if self.headers.get('X-Lab-Token')!=svc.token: self.send_json(403,{'error':'lab token required'}); return
                mode=body.get('mode','none') if self.path=='/fault' else 'none'; delay=body.get('delay_ms',0) if mode=='delay' else 0
                if mode not in ('none','error','delay') or not isinstance(delay,(int,float)) or not 0<=delay<=1000: self.send_json(400,{'error':'unsupported lab fault'}); return
                with svc.lock: svc.fault=mode; svc.delay_ms=delay
                self.send_json(200,{'accepted':True}); return
            self.send_json(404,{'error':'not found'})
        def log_message(self,fmt,*args): pass
    return Handler

def main():
    p=argparse.ArgumentParser(); p.add_argument('--role',choices=['source','processor','sink'],default=os.getenv('LAB_ROLE','source')); p.add_argument('--port',type=int,default=int(os.getenv('LAB_PORT','8080'))); p.add_argument('--bind',default=os.getenv('LAB_BIND','127.0.0.1')); args=p.parse_args(); token=os.environ.get('LAB_TOKEN');
    if not token: raise SystemExit('Set LAB_TOKEN for isolated lab control')
    ThreadingHTTPServer((args.bind,args.port),handler(Service(args.role,token))).serve_forever()
if __name__=='__main__': main()
