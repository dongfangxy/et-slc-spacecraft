"""Three-axis tracking. All times are in s. Torque and rate units are N m and rad/s."""
from math import sqrt,exp,cos,sin,atan2,pi,e
import numpy as np
from numba import njit

J0=np.array([[20.,2.,.9],[2.,17.,.5],[.9,.5,15.]])
names=['Hold','Join','Learn','Clock','VLI','Fade','Linear','PI','Fixed','Safe','PIjoin']
# Profiles 0 nominal, 1 varying inertia and disturbance, 2 also actuator dynamics,
# 3 local initial error, 4 exact tracking, 5 constant reference and disturbance.
@njit(cache=True)
def cross(x,y):
    return np.array([x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]])

@njit(cache=True)
def reference(t,profile):
    if profile==5:
        return np.zeros(3),np.zeros(3)
    c=.01*cos(.1*t);s=.01*sin(.1*t)
    wd=np.array([c,-s,-c])
    fd=J0@np.array([-.1*s,-.1*c,.1*s])+cross(wd,J0@wd)
    return wd,fd

@njit(cache=True)
def rate(q,w,wd):
    return w-wd+2*q[3]*cross(q,wd)-2*cross(q,cross(q,wd))

@njit(cache=True)
def rhs(t,q,w,u,wd,profile,bias,diag,phase):
    we=rate(q,w,wd)
    dp=.5*(cross(q,we)+q[3]*we)
    dq=np.array([dp[0],dp[1],dp[2],-.5*(q[0]*we[0]+q[1]*we[1]+q[2]*we[2])])
    A=20.+diag[0];B=17.+diag[1];C=15.+diag[2]
    if profile==1 or profile==2:
        st=sin(.5*t); dec=exp(-.1*t)
        A+=(3+st)*dec+1;B+=(4+cos(.5*t))*dec+2;C+=(5+st)*dec-1
        p=(.5+sqrt(w@w))*t
        dist=bias+.001*np.array([-3*cos(p+phase)-6*sin(.3*p+phase),
            1.5*sin(p+phase)-3*cos(.5*p+phase),-3*sin(p+phase)+8*sin(.4*p+phase)])
    else:
        dist=bias
    jw=np.array([A*w[0]+2*w[1]+.9*w[2],2*w[0]+B*w[1]+.5*w[2],.9*w[0]+.5*w[1]+C*w[2]])
    b=u+dist-cross(w,jw)
    # adjugate of the instantaneous inertia
    m0=B*C-.25;m1=.45-2*C;m2=1-.9*B;m3=A*C-.81;m4=1.8-.5*A;m5=A*B-4
    dw=np.array([m0*b[0]+m1*b[1]+m2*b[2],m1*b[0]+m3*b[1]+m4*b[2],
                 m2*b[0]+m4*b[1]+m5*b[2]])/(A*m0+2*m1+.9*m2)
    return dq,dw

@njit(cache=True)
def simulate(mode,K,sigma,delta,L,kbar,rho,profile,dt,duration,bias,diag,phase,init,keep,
             h=.04,tau=.02,T=.92,eps=.02,decay=.15,ki=.0):
    n=round(duration/dt); lag=round(tau/dt); stride=round(h/dt); timeout=round(T/dt)
    nd=round(.01/dt)
    assert min(lag,nd)>0 and abs(lag*dt-tau)+abs(stride*dt-h)+abs(timeout*dt-T)+abs(nd*dt-.01)<1e-10
    assert tau<=h and timeout%stride==0 and 0.<rho<kbar<1.
    delta_m=(kbar-rho)*L/(sqrt(2*e)*(1-rho))
    cap=.96-delta_m
    if mode==0 or mode==7:cap=.96
    if mode==6:cap=.96*(1-kbar)/(1-rho)
    assert cap>0
    q=np.array([init[0],init[1],init[2],sqrt(1-init@init)])
    w=np.zeros(3)
    if profile==3 or profile==4:w=reference(0.,profile)[0]
    old=np.zeros(3); cmd=np.zeros(3); age=timeout; packets=0
    rb=np.zeros((lag,3));zb=np.zeros((lag,3));pipe=np.zeros((nd,3))
    motor1=np.zeros(3);motor2=np.zeros(3);integral=np.zeros(3)
    last=np.zeros(3); prior=np.zeros(3); tv=0.;peak_rate=0.
    trace=np.empty((n if keep else 0,22))
    es=0.;tail=0.;er=0.;wr=0.;power=0.;fuel=0.;sat=0;peak=0.;peak_m=0.;clips=0;worst=0.;tailmax=0.
    for i in range(n):
        t=dt*i;wd,ff=reference(t,profile)
        we=rate(q,w,wd);s=we+sigma*q[:3]
        hit=False
        if mode!=4 and i%stride==0:
            new=-K*s
            if mode==7 or mode==10:
                # Conditional integration at the check clock, using the previous sample.
                if i>0:
                    for j in range(3):
                        if abs(-K*prior[j]+integral[j])<cap or (-K*prior[j]+integral[j])*prior[j]>0:
                            integral[j]-=ki*h*prior[j]
                new+=integral
                prior=s.copy()
            nxt=np.clip(new,-cap,cap)
            diff=nxt-cmd
            if age>=timeout or sqrt(diff@diff)>eps*exp(-decay*t)+delta:
                hit=True;packets+=1
                if np.max(np.abs(new))>cap:clips+=1
                old=cmd.copy()
                if mode==5:old*=1-age/timeout
                cmd=nxt;age=0
        b=cmd.copy()
        if mode==5:
            b*=1.-max(age,lag)/timeout
        if mode!=0 and mode!=7 and age<lag:
            b=old+(b-old)*(age/lag)
        zp=zb[i%lag];bp=rb[i%lag]
        k=np.zeros(3)
        if mode==4: # VLI from Zhang et al. (2021), continuous update, requested torque history
            xi=1.+sqrt(w@w)+w@w
            k=np.exp(-4*(np.abs(zp)+.1)**2)
            z=k*zp-2*xi*(we+q[:3])
            req=z
        else:
            if mode==2 or mode==5:
                k=rho+(kbar-rho)*np.exp(-(zp/L)**2)
            elif mode==3:k[:]=.999-.079*exp(-6*t)
            elif mode==6 or mode==8:k[:]=kbar
            elif mode==9:k[:]=1.-(1.-rho)*cap/.96
            if mode==0 or mode==1 or mode==7 or mode==10:z=b.copy()
            else:z=k*zp+b-rho*bp
            req=ff+z
        rb[i%lag]=b
        zb[i%lag]=z
        u=np.clip(req,-1.,1.)
        if mode==3 or mode==8:zb[i%lag]=u-ff
        if mode==9:
            assert np.max(np.abs(req))<=1+1e-11
        if mode==2 or mode==5:
            assert np.max(np.abs(z-b))<=delta_m+1e-11 and np.max(np.abs(req))<=1+1e-11
        # Piecewise constant delivery over a numerical step. Two first-order stages
        # with equal time constants have an exact update for this input.
        if profile==2:
            past=pipe[i%nd].copy();pipe[i%nd]=u
            m=.95*np.sign(past)*np.maximum(np.abs(past)-.001,0.)+.001
            a=dt/.03
            mid=m+exp(-a/2)*(motor2-m+(motor1-m)*a/2)
            delivered=motor2.copy()
            motor2=m+exp(-a)*(motor2-m+(motor1-m)*a)
            motor1=m+exp(-a)*(motor1-m)
        else:
            delivered=u;mid=u
        theta=2*atan2(sqrt(q[0]**2+q[1]**2+q[2]**2),abs(q[3]))*180/pi
        es+=theta**2;er+=we@we;power+=u@u;fuel+=np.abs(u).sum()
        if i>=n-round(20/dt):
            tail+=theta**2;wr+=we@we;tailmax=max(tailmax,theta)
        if np.max(np.abs(req))>1.+1e-12:sat+=1
        peak=max(peak,np.max(np.abs(req)));peak_m=max(peak_m,np.max(np.abs(z-b)))
        if i:
            tv+=np.abs(u-last).sum()
            peak_rate=max(peak_rate,np.max(np.abs(u-last))/dt)
        last=u.copy()
        worst=max(worst,sqrt(s@s))
        if keep:
            trace[i,0]=t;trace[i,1]=theta;trace[i,2:5]=we;trace[i,5:8]=u
            trace[i,8:11]=req;trace[i,11:14]=delivered;trace[i,14:17]=k
            trace[i,17:20]=b;trace[i,20]=1. if hit else 0.;trace[i,21]=sqrt(s@s)
        dq,dw=rhs(t,q,w,delivered,wd,profile,bias,diag,phase)
        wm,_=reference(t+.5*dt,profile)
        dq2,dw2=rhs(t+dt/2,q+dt/2*dq,w+dt/2*dw,mid,wm,profile,bias,diag,phase)
        q+=dt*dq2;w+=dt*dw2;q/=sqrt(q@q);age+=1
    return np.array([packets,clips,sqrt(es/n),sqrt(tail/round(20/dt)),tailmax,sqrt(er/n),
              sqrt(wr/round(20/dt)),power*dt,fuel*dt,peak,sat*dt,tv,peak_rate,peak_m,worst]),trace

fields='packets command_clips angle_rms tail_rms tail_max rate_rms tail_rate energy impulse peak_request over_s tv grid_rate memory max_s'.split()
def trial(method='Learn',K=32.,sigma=.6,delta=.004,L=.05,kbar=.999,rho=.98,
          profile=0,dt=.005,duration=100.,bias=None,diag=None,phase=0.,init=None,keep=False,
          h=.04,tau=.02,T=.92,eps=.02,decay=.15,ki=0.):
    if bias is None:bias=[0,0,0] if profile==4 else [.003,-.002,-.001]
    if diag is None:diag=[0,0,0]
    if init is None:init=([0,0,0] if profile in [4,5] else [.012,-.01,.008] if profile==3 else [-.2,.3,-.2])
    y,x=simulate(names.index(method),float(K),float(sigma),float(delta),float(L),float(kbar),
        float(rho),int(profile),float(dt),float(duration),np.array(bias,dtype=float),np.array(diag,dtype=float),
        float(phase),np.array(init,dtype=float),keep,float(h),float(tau),float(T),float(eps),float(decay),float(ki))
    assert np.isfinite(y).all()
    return dict(zip(fields,y.tolist())),x
