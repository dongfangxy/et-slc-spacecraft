"""Delivery audit of the frozen 64-case panel. No gain selection or fresh random draws."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv,json,math,sys
import numpy as np
from engine import trial

def check(args):
    ref,options,case=args
    y,z=trial(**options,profile=2,dt=.001,keep=True,**case)
    for k,v in y.items():
        assert math.isclose(v,float(ref[k]),abs_tol=1e-11,rel_tol=1e-9),(k,ref['method'],ref['label'],v,ref[k])
    power=(z[:,11:14]**2).sum(axis=1)
    # Recompute the motor output by discrete convolution with the step response.
    from scipy.signal import fftconvolve
    a=z[:,5:8]
    drive=.95*np.sign(a)*np.maximum(np.abs(a)-.001,0.)+.001
    delayed=np.vstack((np.full((10,3),.001),drive[:-10]))
    x=z[:,0]/.03
    impulse=np.diff(1.-(1.+x)*np.exp(-x),prepend=0.)
    independent=fftconvolve(delayed,impulse[:,None],axes=0)[:len(z)]
    residual=np.max(abs(independent-z[:,11:14]))
    assert residual<1e-10
    Ja=.001*power.sum()
    assert abs(Ja-.001*np.sum(independent**2))<1e-9
    events=np.flatnonzero(z[:,20]>0)[1:]
    # Changes in the held or joined command exactly at the packet time.
    jump=np.max(abs(z[events,17:20]-z[events-1,17:20]),axis=1)
    if options['method'] in ['Learn','PIjoin','Join','Safe']:
        assert np.max(jump)<1e-12
    return dict(mission=int(ref['label']),method=ref['method'],angle_rms=y['angle_rms'],tail_rms=y['tail_rms'],
                packets=y['packets'],Ju=y['energy'],Ja=float(Ja),tv=y['tv'],request_peak=y['peak_request'],
                max_update_in_joined_or_held_signal=float(jump.max()),motor_error=float(residual))

def main(root,out,workers):
    out.mkdir(exist_ok=False,parents=True)
    panel=root/'validation'
    designs=json.loads((panel/'design.json').read_text())
    cases=json.loads((panel/'missions.json').read_text())
    with (panel/'paired.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(cases)==64 and len(rows)==384
    args=[(r,designs[r['method']],cases[int(r['label'])]) for r in rows]
    trial(duration=20.)
    with ProcessPoolExecutor(workers) as pool:
        records=list(pool.map(check,args))
    with (out/'paired.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    def get(k,v):
        zz=sorted((r for r in records if r['method']==k),key=lambda r:r['mission'])
        assert [r['mission'] for r in zz]==list(range(64))
        return np.array([r[v] for r in zz])
    summary={}
    for key in designs:
        summary[key]={}
        for field in list(records[0])[2:]:
            a=get(key,field);b=get('Learn',field)
            summary[key][field]=dict(mean=float(a.mean()),min=float(a.min()),max=float(a.max()),
                 ET_SLC_lower=int((b<a).sum()),ET_SLC_higher=int((b>a).sum()),
                 mean_reduction_percent=float(100*(1-b.mean()/a.mean())) if a.mean()>0 else None)
        print(key,summary[key]['Ja'],flush=True)
    (out/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 3)
