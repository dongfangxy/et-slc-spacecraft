"""Independent checks on saved trajectories, without importing the simulation engine."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import lfilter
import csv,json,sys,math
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data'
def read(path):
    with (root/path).open() as f:return list(csv.DictReader(f))
def ff(t):
    wd=.01*np.array([np.cos(t*.1),-np.sin(t*.1),-np.cos(t*.1)]).T
    dw=.001*np.array([-np.sin(t*.1),-np.cos(t*.1),np.sin(t*.1)]).T
    J=np.array([[20,2,.9],[2,17,.5],[.9,.5,15]])
    return wd,dw@J+np.cross(wd,wd@J)
def rate(t,q,w):
    ref=ff(t)[0]
    return w-Rotation.from_quat(q).inv().apply(ref)
def check_trace(p):
    x=np.load(root/f'results/trace_{p}_Learn.npz')['trace']
    t=x[:,0];dt=t[1];N=len(t);assert N==100000 and dt==.001
    wd,fd=ff(t); z=x[:,5:8]-fd
    zp=np.vstack([np.zeros((20,3)),z[:-20]])
    m=x[:,17:20];old=np.vstack([np.zeros((20,3)),m[:-20]])
    extra=.019*zp*np.exp(-np.square(zp/.05))
    # Apply 20 interlaced first-order filters, independently of the stored intensity.
    history=lfilter([1],[1,-.98],extra.reshape(-1,20,3),axis=0).reshape(-1,3)
    residual=abs(z-m-history).max()
    assert residual<1e-11 and abs(z).max()<.96
    rows=read('results/baseline.csv')
    official=next(r for r in rows if r['method']=='Learn' and int(r['profile'])==p)
    times=np.flatnonzero(x[:,20])
    assert times[0]==0 and len(times)==int(float(official['packets']))
    assert (times%40==0).all() and np.diff(times).max()<=920
    assert abs(np.sqrt(np.mean(x[-20000:,1]**2))-float(official['tail_rms']))<1e-10
    # Reintegrate a full delivered-torque record. Reconstruct a distinct quaternion
    # representation for the rotation and solve J(t) w'=v by a dense solve.
    u=x[:,5:8];deliv=u.copy();mid=u.copy()
    if p==2:
        m=.95*np.sign(u)*np.maximum(abs(u)-.001,0)+.001
        m=np.vstack([np.full((10,3),.001),m[:-10]])
        # step response of a repeated pole sampled at full and half steps
        from scipy.signal import fftconvolve
        def step(t):return 1-(1+t/.03)*np.exp(-t/.03)
        def filter_at(shift):
            b=np.diff(step(t+shift),prepend=0.)
            return fftconvolve(m,b[:,None],axes=0)[:N]
        deliv=filter_at(0.);mid=filter_at(dt/2)
    delivery_error=abs(deliv-x[:,11:14]).max()
    assert delivery_error<1e-11
    def ode(t,q,w,u):
        J=np.array([[20.,2.,.9],[2.,17.,.5],[.9,.5,15.]])
        d=np.array([.003,-.002,-.001])
        if p==2:
            J+=np.diag(np.exp(-.1*t)*np.array([3+np.sin(.5*t),4+np.cos(.5*t),5+np.sin(.5*t)])+[1.,2.,-1.])
            a=(.5+np.linalg.norm(w))*t
            d+=.001*np.array([-3*np.cos(a)-6*np.sin(.3*a),1.5*np.sin(a)-3*np.cos(.5*a),-3*np.sin(a)+8*np.sin(.4*a)])
        e=rate(t,q,w)
        dq=.5*np.r_[q[3]*e+np.cross(q[:3],e),-q[:3]@e]
        return dq,np.linalg.solve(J,u+d-np.cross(w,J@w))
    q=np.array([-.2,.3,-.2,np.sqrt(.83)]);w=np.zeros(3)
    ae=0.;ve=0.;stored=np.zeros(3);last=-920;pe=0.;c=np.zeros(3)
    for j in range(N):
        ae=max(ae,abs(Rotation.from_quat(q).magnitude()*180/np.pi-x[j,1]))
        if j%40==0:
            e=rate(t[j],q,w); ve=max(ve,abs(e-x[j,2:5]).max())
            new=np.clip(-32*(e+.6*q[:3]),-.9396281077321832,.9396281077321832)
            fire=(j-last>=920 or np.linalg.norm(new-c)>.02*np.exp(-.15*t[j])+.004)
            assert fire==bool(x[j,20])
            if fire:stored=c;c=new;last=j
        a=min(1,(j-last)/20)
        pe=max(pe,abs((1-a)*stored+a*c-x[j,17:20]).max())
        dq,dw=ode(t[j],q,w,deliv[j]);dq,dw=ode(t[j]+dt/2,q+dt/2*dq,w+dt/2*dw,mid[j])
        q+=dt*dq;w+=dt*dw;q/=np.linalg.norm(q)
    assert ae<1e-5 and ve<1e-7 and pe<1e-6
    return dict(angle_deg=ae,rate_error=ve,packet_curve=pe,memory=residual,delivery=delivery_error,packets=len(times))
def validate():
    checks={str(p):check_trace(p) for p in [0,2]}
    for name in ['results','validation']:
        for src in (root/name).glob('*.csv'):
            for row in read(src):
                if row['method']=='Learn':
                    assert float(row['peak_request'])<=1 and float(row['over_s'])==0
    data=read('validation/paired.csv')
    assert len(data)==384 and all(float(x['packets'])<=240 for x in data)
    J=json.loads((root/'validation/design.json').read_text())
    for method,design in J.items():
        rows=[r for r in read('validation/grid.csv') if r['method']==method and float(r['packets'])<=230
              and float(r['over_s'])==0 and float(r['angle_rms'])<=8.65]
        best=min(rows,key=lambda r:float(r['tail_rms']))
        assert all(float(best[k])==v for k,v in design.items() if k!='method')
    print(json.dumps(checks,indent=2,default=float))
if __name__=='__main__':validate()
