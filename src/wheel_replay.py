"""Offline inverse dynamics of three ideal orthogonal reaction wheels.
Run from 04_Simulation. No new reference, controller gains or disturbance draws.
The locked inertia includes the rotor inertias. H is relative spin momentum,
resolved in body axes; wheel speed management and hardware effects are excluded.
"""
import json,sys
from pathlib import Path
import numpy as np
from numba import njit
from engine import J0,cross,trial

@njit(cache=True)
def replay(torque,dt,substeps):
    inv=np.linalg.inv(J0)
    w=np.zeros(3)
    H=np.zeros(3)
    pd=np.zeros(3)
    ph=np.zeros(3)
    err=0.
    bias=np.array([.003,-.002,-.001])
    step=dt/substeps
    for u in torque:
        for _ in range(substeps):
            dh=-u-cross(w,H)
            dw=inv@(u+bias-cross(w,J0@w))
            hm=H+.5*step*dh
            wm=w+.5*step*dw
            dhm=-u-cross(wm,hm)
            dwm=inv@(u+bias-cross(wm,J0@wm))
            # Independent check of the coupled body + rotor balance at midpoint.
            err=max(err,np.max(np.abs(J0@dwm+dhm+cross(wm,J0@wm+hm)-bias)))
            pd=np.maximum(pd,np.abs(dh))
            pd=np.maximum(pd,np.abs(dhm))
            H+=step*dhm
            w+=step*dwm
            pd=np.maximum(pd,np.abs(-u-cross(w,H)))
            ph=np.maximum(ph,np.abs(H))
    return ph,pd,H,w,err

def main(root,output):
    data=[]
    for dt in [.001,.0005,.00025]:
        values,z=trial(method='Learn',profile=0,dt=dt,keep=True)
        if dt==.001:
            saved=np.load(root/'results'/'trace_0_Learn.npz')['trace']
            np.testing.assert_allclose(z,saved,rtol=1e-9,atol=1e-10)
        assert values['over_s']==0 and np.max(abs(z[:,8:11]-z[:,11:14]))==0
        u=np.ascontiguousarray(z[:,11:14])
        h0,t0,_,_,_=replay(u,dt,1)
        h,t,end,w,err=replay(u,dt,2)
        assert err<1e-12
        data.append(dict(dt=dt,packets=int(values['packets']),max_abs_body_torque=np.max(abs(u),axis=0).tolist(),
                         max_abs_spin_momentum=h.tolist(),max_abs_spin_torque=t.tolist(),
                         final_H=end.tolist(),final_w=w.tolist(),balance_residual=err,
                         substep_delta_H=float(max(abs(h-h0))),substep_delta_torque=float(max(abs(t-t0)))))
    output.write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(data)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
