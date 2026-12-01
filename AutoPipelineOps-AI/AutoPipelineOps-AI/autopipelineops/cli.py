import argparse
from .config import load_config
from .experiment import run_suite,VARIANTS

def main(argv=None):
    p=argparse.ArgumentParser(prog='autopipelineops'); sub=p.add_subparsers(dest='command',required=True)
    for name in ('run','ablate'):
        a=sub.add_parser(name); a.add_argument('--config'); a.add_argument('--out',default='results/'+name); a.add_argument('--device',default='auto'); a.add_argument('--seed',type=int); a.add_argument('--trials',type=int); a.add_argument('--epochs',type=int); a.add_argument('--no-figures',action='store_true'); a.add_argument('--methods',default='full' if name=='run' else ','.join(VARIANTS))
    b=sub.add_parser('benchmark'); b.add_argument('dataset',choices=['hdfs','bgl','rcaeval','alibaba']); b.add_argument('--data',required=True); b.add_argument('--labels'); b.add_argument('--out',default='results/benchmark'); b.add_argument('--max-lines',type=int); b.add_argument('--seed',type=int,default=0); b.add_argument('--epochs',type=int,default=5); b.add_argument('--device',default='auto'); b.add_argument('--suite',default='RE2'); b.add_argument('--horizon',type=int,default=300)
    d=sub.add_parser('download'); d.add_argument('dataset',choices=['rcaeval']); d.add_argument('--out',required=True); d.add_argument('--suite',default='RE2'); d.add_argument('--system',choices=['OB','SS','TT']); d.add_argument('--limit',type=int)
    r=sub.add_parser('replay'); r.add_argument('--checkpoint',required=True); r.add_argument('--run-id',required=True); r.add_argument('--device',default='auto'); r.add_argument('--out',default='results/replay.json')
    t=sub.add_parser('tune'); t.add_argument('--config'); t.add_argument('--out',default='results/tuning'); t.add_argument('--device',default='auto'); t.add_argument('--n-trials',type=int,default=50)
    v=sub.add_parser('scale'); v.add_argument('--config'); v.add_argument('--out',default='results/scaling'); v.add_argument('--device',default='auto'); v.add_argument('--sizes',default='8,16,32,64,128'); v.add_argument('--repetitions',type=int,default=20)
    a=p.parse_args(argv)
    if a.command in ('run','ablate'):
        cfg=load_config(a.config,seed=a.seed,trials=a.trials,epochs=a.epochs); run_suite(cfg,a.out,a.methods.split(','),a.device,not a.no_figures)
    elif a.command=='benchmark':
        from .benchmarks import run_benchmark
        run_benchmark(a)
    elif a.command=='replay':
        from .checkpoint import load_checkpoint
        from .simulator import make_specs
        from .recovery import rollout
        from .config import dump_json,seed_all
        from pathlib import Path
        cfg,model,norm,thresholds,diag,policy,dev=load_checkpoint(a.checkpoint,a.device); seed_all(cfg.seed,cfg.threads); spec=next((s for s in make_specs(cfg) if s.run_id==a.run_id),None)
        if spec is None: raise ValueError('Unknown run ID; see splits.json')
        Path(a.out).parent.mkdir(parents=True,exist_ok=True); dump_json(a.out,rollout(spec,cfg,model,norm,thresholds,diag,policy,dev)); print(f'Replay saved to {a.out}')
    elif a.command=='tune':
        from .research import tune
        tune(load_config(a.config),a.out,a.device,a.n_trials)
    elif a.command=='scale':
        from .research import scale
        scale(load_config(a.config),a.out,a.device,tuple(map(int,a.sizes.split(','))),a.repetitions)
    else:
        from .benchmarks import download_rcaeval
        download_rcaeval(a.out,a.suite,a.system,a.limit)

if __name__=='__main__': main()
