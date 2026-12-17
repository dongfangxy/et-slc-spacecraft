"""Generate all tables and compressed traces in a fresh output directory."""
from pathlib import Path
import json,csv,sys,platform
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import numba
from engine import trial
from itertools import product
fixed=['Hold','Join','Safe','Clock','Fade','Learn','PI','VLI','Fixed']
tune=['Hold','Join','Safe','Learn','PI']
def writer(out,name,rows):
    with (out/(name+'.csv')).open('x',newline='',encoding='utf-8') as stream:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
def job(arg):
    label,pars,save=arg
    summary,x=trial(**pars,keep=bool(save))
    if save: np.savez_compressed(save,trace=x)
    return dict(label=label,**{k:v for k,v in pars.items() if k not in ('bias','diag','init')},**summary)
def main(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    (out/'versions.json').write_text(json.dumps(dict(python=platform.python_version(),numba=numba.__version__,numpy=np.__version__,seed=311216),indent=2))
    trial(duration=20.)
    with ProcessPoolExecutor(workers) as pool:
        def batch(name,seq):
            rows=list(pool.map(job,seq));writer(out,name,rows)
            print(name,len(rows),flush=True)
            return rows
        batch('baseline',[(m,dict(method=m,profile=p,dt=.001,ki=12. if m=='PI' else 0.),
            out/f'trace_{p}_{m}.npz' if p in (0,2) and m in ('Learn','Join','Hold','Clock','PI') else None)
            for p in [0,1,2] for m in fixed])
        batch('local',[(m,dict(method=m,profile=p,dt=.001),None) for p in [3,4,5] for m in ('Hold','Join','Learn')])
        batch('resolution',[(m,dict(method=m,profile=p,dt=dt,ki=12. if m=='PI' else 0.),None)
            for p in [0,2] for m in fixed for dt in [.002,.0005]])
        grid=batch('grid',[(m,dict(method=m,K=K,delta=delta,profile=2,ki=ki,dt=.002),None)
            for m,K,delta in product(tune,[20,24,32,40,48,64],[.002,.004,.008,.016])
            for ki in ([4.,12.,36.,72.,144.] if m=='PI' else [0.])])
        design={}
        for m in tune:
            valid=[r for r in grid if r['method']==m and r['packets']<=240 and r['over_s']==0 and r['angle_rms']<=8.65]
            assert valid,m
            best=min(valid,key=lambda r:r['tail_rms'])
            design[m]={k:best[k] for k in ['method','K','ki','delta']}
        (out/'design.json').write_text(json.dumps(design,indent=2))
        print(design,flush=True)
        rng=np.random.default_rng(311216)
        panel=[];runs=[]
        for i in range(32):
            v=dict(phase=float(rng.uniform(0,2*np.pi)),bias=(np.array([.003,-.002,-.001])+rng.uniform(-.002,.002,3)).tolist(),
                   diag=rng.uniform(-1.,1.,3).tolist(),init=(np.array([-.2,.3,-.2])+rng.uniform(-.025,.025,3)).tolist())
            panel.append(v)
            for m in tune:
                runs.append((i,dict(**design[m],profile=2,dt=.001,**v),None))
        (out/'missions.json').write_text(json.dumps(panel,indent=2))
        batch('paired',runs)
        batch('sensitivity',[(m,dict(method=m,K=K,profile=2,dt=.001,delta=.004,tau=ta,L=L),None)
            for m in ('Learn','Join') for K in [24,32,40,48] for ta in [.01,.02,.04] for L in [.025,.05,.10]])
        batch('verification',[(m,dict(**design[m],profile=2,dt=dt),None)
              for m in tune for dt in [.001,.0005]])
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3)
