"""Analytic design checks and numerical witnesses, independent of the tracking solver."""
from pathlib import Path
import math,json,csv,sys
import numpy as np
from scipy.optimize import brentq
from math import sqrt,exp,log,pi,asin

J=np.array([[20.,2.,.9],[2.,17.,.5],[.9,.5,15.]])
lo,hi=np.linalg.eigvalsh(J)[[0,-1]]
a=sqrt(hi/lo);g=(hi-lo)/2;O=sqrt(2)*.01;B=.1*O
D,U,L=.04,1.,.05
rho,k=.98,.999
delta=(k-rho)*L/((1-rho)*sqrt(2*math.e))
C=U-D-delta
K,sig,h,tau,threshold,eps=32.,.6,.04,.02,.004,.02
R=.035
def bounds(x):
    Q=x/sig
    W=2*x
    H=W+2*O*Q
    F=g*(2*O+H)*H+hi*(O+sig/2)*W+2*hi*B*Q+.004
    M=(F+min(K*x,sqrt(3)*C)+sqrt(3)*delta)/lo
    E=F+sqrt(3)*delta+threshold+K*(h+tau)*M
    return F,M,E
def mem(x):
    return (k-rho)*x*np.exp(-(x/L)**2)
def static(x):
    return 1.-(k-rho)/(1.-rho)*np.exp(-(x/L)**2)
def report():
    F,M,E=bounds(R)
    gate=min(K*R/a,C)
    x=brentq(lambda r:a*bounds(r)[2]/K-r,0,R)
    q=np.array([.012,-.01,.008]);w=np.array([.01,0.,-.01])
    s=2*sqrt(1.-q@q)*np.cross(q,w)-2*np.cross(q,np.cross(q,w))+sig*q
    initial=sqrt(s@J@s/lo)+a*tau*M
    assert E+eps<gate and initial<R and np.linalg.norm(q)<R/sig<1
    assert hi*(B+O**2)<D
    dm=.01;ratio=.1
    minL=dm/sqrt(-log((1-ratio)*(1-rho)/(k-rho)))
    maxL=(U-D-C)*sqrt(2*math.e)*(1-rho)/(k-rho)
    assert minL<L<=maxL+1e-12 and static(dm)<ratio
    # Exact sharpness at one phase. The first full knot has zero stored excess.
    peak=L/sqrt(2);base=peak-delta
    m=0.
    for j in range(2000):
        m=rho*m+mem(base+m)
    worst=D+C+m
    assert abs(worst-U)<1.e-12 and 0.<base<C
    d=np.array([.003,-.002,-.001])
    angle=360/pi*asin(np.linalg.norm(static(d)*d)/(K*sig))
    hold=360/pi*asin(np.linalg.norm(d)/(K*sig))
    assert np.max(abs(static(d)*d))<C
    return dict(delta=delta,C=C,lo=lo,hi=hi,feedforward_bound=hi*(B+O**2),F=F,M=M,E=E,
                test=E+eps,gate=gate,initial=initial,Q=R/sig,ult_s=x,ult_q=x/sig,ult_angle=360/pi*asin(x/sig),
                rot_rate=2*x,static_target=ratio,ratio_at_dm=float(static(dm)),L_min=minL,L_max=maxL,
                safe=1-(1-rho)*C/(U-D),sharp_start=base,sharp_peak=worst,static_angle=angle,hold_angle=hold)
def main(out):
    out.mkdir(parents=True,exist_ok=False)
    summary=report()
    rng=np.random.default_rng(311218)
    peak=0.;err=0.
    for i in range(500):
        # Uniform histories including partial linear transitions; 20 phases per tau.
        old=np.zeros((20,3));bp=np.zeros_like(old)
        m=np.zeros_like(old);last=np.zeros(3)
        for event in range(15):
            c=rng.uniform(-C,C,3)
            for step in range(2*int(rng.integers(1,24))):
                b=last+np.minimum(1.,step+np.arange(20)[:,None]/20)*(c-last)
                u=(rho+(k-rho)*np.exp(-(old/L)**2))*old+b-rho*bp
                m=rho*m+mem(old)
                err=max(err,np.max(abs(u-b-m)))
                peak=max(peak,np.max(abs(u)))
                bp=b;old=u
            last=c
    assert peak+D<=1. and err<1e-12
    summary.update(random_peak=float(peak),identity_error=float(err))
    (out/'certificate.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':main(Path(sys.argv[1]))
