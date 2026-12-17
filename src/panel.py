"""Equal-size tuning grids, then new paired tests. Seed, selection rule and range are fixed."""
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from study import writer,job,trial
import numpy as np
import json,sys

methods=['Hold','Join','Safe','PI','PIjoin','Learn']
def main(out,workers=4):
    out.mkdir(exist_ok=False,parents=True)
    trial(duration=20.)
    with ProcessPoolExecutor(workers) as pool:
        def batch(name,tasks):
            rows=list(pool.map(job,tasks));writer(out,name,rows)
            print(name,len(rows),flush=True)
            return rows
        tests=[]
        for m,K,delta in product(methods,[20,24,32,40,48,64],[.002,.004,.008,.016]):
            for extra in ([dict(ki=x) for x in [4,12,36,72,144]] if m.startswith('PI') else
                    [dict(rho=x) for x in [.92,.94,.96,.98,.99]] if m=='Learn' else [{}]):
                tests.append((m,dict(method=m,K=K,delta=delta,profile=2,dt=.002,**extra),None))
        grid=batch('grid',tests)
        design={}
        for m in methods:
            valid=[r for r in grid if r['method']==m and r['packets']<=230 and r['over_s']==0 and r['angle_rms']<=8.65]
            best=min(valid,key=lambda r:r['tail_rms'])
            design[m]={k:best[k] for k in ['method','K','ki','delta','rho'] if k in best}
        (out/'design.json').write_text(json.dumps(design,indent=2))
        print(design,flush=True)
        rng=np.random.default_rng(311217)
        missions=[];runs=[]
        for i in range(64):
            v=dict(phase=float(rng.uniform(0,2*np.pi)),bias=(np.array([.003,-.002,-.001])+rng.uniform(-.002,.002,3)).tolist(),
                   diag=rng.uniform(-1.,1.,3).tolist(),init=(np.array([-.2,.3,-.2])+rng.uniform(-.025,.025,3)).tolist())
            missions.append(v)
            for m in methods:
                runs.append((i,dict(**design[m],profile=2,dt=.001,**v),None))
        (out/'missions.json').write_text(json.dumps(missions,indent=2))
        batch('paired',runs)
        batch('verify',[(m,dict(**design[m],profile=2,dt=dt),None)
              for m in methods for dt in [.001,.0005]])
        batch('refine',[(i,dict(**design[m],profile=2,dt=.0005,**missions[i]),None)
              for i in range(8) for m in methods])
if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3)
