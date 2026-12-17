"""Plot the archived study without running the simulation."""
import csv,sys,json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import matplotlib as mpl
home=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data'
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd()/'plots'
if __name__=='__main__' or len(sys.argv)>2:
    out.mkdir(exist_ok=False,parents=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9.3,
    'axes.linewidth':.75,'axes.edgecolor':'#35414c','pdf.fonttype':42,'xtick.direction':'in',
    'ytick.direction':'in','xtick.labelsize':8.65,'ytick.labelsize':8.65,'axes.axisbelow':True,
    'xtick.major.pad':3,'ytick.major.pad':3,'grid.color':'#dce2e6','grid.linewidth':.46})
# Classic MATLAB primaries on white. Reserve red for the proposed control.
blue,red,black,gray='#0000FF','#FF0000','#000000','#666666'
def panel(ax,tag,right=False):
    ax.grid(True)
    ax.text(.975 if right else .031,.93,'('+tag+')',fontweight='bold',va='top',ha='right' if right else 'left',transform=ax.transAxes,bbox=dict(facecolor='white',pad=.4,edgecolor='none',alpha=.9))
def save(f,name):
    f.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    f.savefig(out/(name+'.png'),dpi=190)
    plt.close(f)
def legend(f,n):
    f.legend(*f.axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.545,1.008),frameon=False,ncol=n,columnspacing=1.15,handlelength=1.9,handletextpad=.45,fontsize=8.8)
def input_data(m):
    return np.load(home/'results'/('trace_2_'+m+'.npz'))['trace']
def design():
    f,(a,b)=plt.subplots(1,2,figsize=(3.47,1.84))
    f.subplots_adjust(left=.169,right=.976,top=.961,bottom=.26,wspace=.59)
    x=np.linspace(.01,.08,500)
    for t in [a,b]:
        t.axvspan(.0430063886,.05,color='#E4E4E4',zorder=0)
        t.set(xlim=(.01,.08),xticks=[.02,.04,.06],xlabel=r'$L$ (N m)')
    a.plot(x,.96-.95*x/np.sqrt(2*np.e),color=blue,lw=1.3)
    a.axhline(.9396281,color=gray,ls='-',lw=.8);a.set(ylim=(.92,.97),yticks=[.92,.94,.96],ylabel=r'$C_{\rm max}$ (N m)')
    b.plot(x,1-.95*np.exp(-(.01/x)**2),color=red,lw=1.3)
    b.axhline(.1,color=gray,ls='-',lw=.8);b.set(ylim=(0,.8),yticks=[0,.2,.4,.6,.8],ylabel='Error ratio')
    panel(a,'a',True);panel(b,'b',True)
    save(f,'design')
def method_key(f,n):
    f.legend(*f.axes[0].get_legend_handles_labels(),loc='upper center',
        bbox_to_anchor=(.52,1.003),frameon=False,ncol=n,columnspacing=.80,
        handlelength=1.35,handletextpad=.32,fontsize=8.55)
def actuator_cost(z):
    """Left-endpoint quadrature of the squared three-axis motor torque.
    A row at time t contributes to the integral at t + dt, including the
    final sample. The initial cumulative value is zero.
    """
    t=z[:,0]
    dt=t[1]-t[0]
    assert t[0]==0 and np.allclose(np.diff(t),dt,atol=1e-12,rtol=0.)
    power=np.sum(z[:,11:14]**2,axis=1)
    return np.r_[t,t[-1]+dt],np.r_[0.,np.cumsum(power)*dt]

def relative_actuator_cost(z,denominator):
    # Zero cost in the reference makes a ratio undefined. Keep those samples
    # absent rather than inserting a fictitious value at startup.
    t,J=actuator_cost(z)
    ratio=np.divide(J,denominator,out=np.full_like(J,np.nan),where=denominator>0.)
    return t,ratio

def response():
    f,(a,b,c,d)=plt.subplots(4,1,figsize=(3.47,4.14),sharex=True)
    f.subplots_adjust(left=.207,right=.954,top=.92,bottom=.107,hspace=.15)
    ref=np.cumsum(input_data('Hold')[:,20]).astype(int)
    assert ref[0]==1 and ref[-1]==221
    zax=c.inset_axes([.46,.083,.477,.29])
    _,baseline=actuator_cost(input_data('Hold'))
    startup=d.inset_axes([.168,.202,.254,.462])
    energy=d.inset_axes([.553,.202,.38,.462])
    for m,co,label in [('Hold',blue,'ET-ZOH'),('PI',black,'ET-PI'),('Learn',red,'ET-SLC (proposed)')]:
        z=input_data(m);t=z[:,0]
        a.plot(t,z[:,1],label=label,lw=1.03,color=co)
        b.plot(t,np.linalg.norm(z[:,2:5],axis=1),color=co,lw=.94)
        ratio=np.cumsum(z[:,20])/ref
        for axis in (c,zax):axis.step(t,ratio,where='post',color=co,lw=.97)
        tj,cost=relative_actuator_cost(z,baseline)
        # Keep the full cost integral from zero. Only the displayed ratio
        # starts at the first periodic check, including in the startup inset.
        visible=tj>=.04
        d.plot(tj[visible],cost[visible],color=co,lw=1.03)
        head=visible & (tj<=.2)
        startup.plot(tj[head],cost[head],color=co,lw=.96)
        view=(tj>=1)&(tj<=10)
        energy.plot(tj[view],cost[view],color=co,lw=.96)
    a.set(yscale='log',ylim=(.001,130),yticks=[.001,.01,.1,1,10,100],ylabel='Attitude error\n(deg)')
    b.set(yscale='log',ylim=(4e-6,.34),yticks=[1e-5,1e-4,1e-3,1e-2,1e-1],ylabel='Rate error\n(rad/s)')
    for ax in [a,b]:ax.yaxis.set_minor_formatter(NullFormatter())
    c.set(ylim=(.62,1.29),yticks=[.7,1.,1.2],ylabel='Packet ratio')
    zax.set(xlim=(80,100),ylim=(.99,1.061),xticks=[80,90,100],yticks=[1,1.05])
    zax.set_xticklabels(['80','90','100 s'])
    zax.tick_params(axis='x',labeltop=True,labelbottom=False,top=True,bottom=False)
    zax.tick_params(labelsize=8.15,pad=1,length=1.8)
    zax.set_yticklabels(['1','1.05'])
    d.set(xlim=(0,100),xticks=[0,20,40,60,80,100],ylim=(.10,1.15),yticks=[.2,.6,1],
        xlabel='Time (s)',ylabel='Torque cost\nratio')
    startup.set(xlim=(.04,.2),ylim=(.10,1.09),xticks=[.04,.2],yticks=[.2,1])
    startup.set_xticklabels(['40','200 ms'])
    startup.set_yticklabels(['0.2','1'])
    startup.tick_params(labelsize=8.15,pad=1,length=1.8)
    energy.set(xlim=(1,10),ylim=(.935,1.085),xticks=[1,5,10],yticks=[.95,1,1.05])
    energy.set_yticklabels(['0.95','1','1.05'])
    energy.set_xticklabels(['1','5','10 s'])
    energy.tick_params(labelsize=8.15,pad=1,length=1.8)
    for ax,tag in zip([a,b,c,d],'abcd'):
        panel(ax,tag,tag!='d')
        for window in ([(.04,.2),(1,10)] if tag=='d' else [(80,100)]):
            ax.axvspan(*window,color='#657890',alpha=.095)
        ax.yaxis.label.set_verticalalignment('center')
        ax.yaxis.set_label_coords(-.187,.50)
        ax.yaxis.label.set_fontsize(8.7)
    d.texts[-1].set_position((.014,.685))
    method_key(f,3);save(f,'response')

def pi_requests(x):
    """Show both one-sided limits at the arrival, with the same reference.
    Holding the correction does not freeze the feedforward torque.
    """
    arrivals=np.flatnonzero(x[1:,20])+1
    delta=x[arrivals,17:20]-x[arrivals-1,17:20]
    prior=x[arrivals,8:11]-delta
    return np.insert(x[:,0],arrivals,x[arrivals,0]),np.insert(x[:,8:11],arrivals,prior,axis=0)

def torque():
    f,axes=plt.subplots(3,1,figsize=(3.47,4.14),sharex=True)
    f.subplots_adjust(left=.16,right=.954,top=.92,bottom=.107,hspace=.135)
    X=[input_data(m) for m in ['Clock','PI','Learn']]
    pi_time,pi_req=pi_requests(X[1])
    h=.04  # First periodic check. Keep the continuous record on the main axes.
    for j,(ax,tag) in enumerate(zip(axes,'abc')):
        # The first two requests stay close to the torque limit; z starts to reverse earlier.
        early=ax.inset_axes([.262,.57,.293,.298])
        recovery=ax.inset_axes([.66,.57,.29,.298])
        late=ax.inset_axes([.298,.143,.64,.295])
        for x,color,name in zip(X,[blue,black,red],['Time-SLC','ET-PI','ET-SLC (proposed)']):
            t,y=(pi_time,pi_req[:,j]) if name=='ET-PI' else (x[:,0],x[:,8+j])
            ax.plot(t,y,color=color,label=name,lw=.98)
            for zoom,pick in [(early,(t>=h)&(t<=2.)),(recovery,(t>=3.)&(t<=8.))]:
                zoom.plot(t[pick],y[pick],color=color,lw=.9)
            end=t>=95.
            late.plot(t[end],1000*y[end],color=color,lw=.92 if name!='Time-SLC' else .8)
        arrivals=np.flatnonzero((X[1][:,0]>=95)&(X[1][:,20]==1))
        late.plot(X[1][arrivals,0],1000*X[1][arrivals,8+j],ls='none',marker='o',color=black,ms=2.15,mew=.2,zorder=4)
        for y in [-1,1]:ax.axhline(y,color='#888888',lw=.6,zorder=1)
        ax.set(ylabel=r'$u^{\rm req}_{'+('xyz'[j])+'}$ (N m)',ylim=(-1.24,1.24),yticks=[-1,0,1])
        for left,right,opacity in [(h,2,.14),(3,8,.075),(95,100,.09)]:
            ax.axvspan(left,right,color=gray,alpha=opacity)
        early.set(xlim=(0,2),xticks=[0,1,2],ylim=[(.75,1.05),(-1.05,-.75),(.15,1.07)][j],
                  yticks=[[.8,1],[-1,-.8],[.3,1]][j])
        early.set_yticklabels([['0.8','1'],['−1','−0.8'],['0.3','1']][j])
        early.set_xticklabels(['0','1','2 s'])
        recovery.set(xlim=(3,8),xticks=[3,8],ylim=(-.35,.95) if j==1 else (-.93,.37),
                     yticks=[0,.8] if j==1 else [-.8,0])
        recovery.set_yticklabels(['0','0.8'] if j==1 else ['−0.8','0'])
        recovery.set_xticklabels(['3','8 s'])
        for zoom in early,recovery:
            zoom.tick_params(axis='x',labeltop=True,labelbottom=False,top=True,bottom=False)
        late.set(xlim=(95,100),xticks=[95,96,97,98,99,100],
                 ylim=[(4.,17.),(19.,28.),(-17.,-8.)][j],yticks=[[6,15],[21,26],[-16,-10]][j])
        late.set_xticklabels(['95','96','97','98','99','100 s'])
        ax.text(.168,.285,'mN m',transform=ax.transAxes,ha='center',va='center',fontsize=8.15,rotation=90)
        for zoom in early,recovery,late:
            zoom.tick_params(labelsize=8.1,pad=1.1,length=1.8)
            for tick in zoom.get_yticklabels()+zoom.get_xticklabels():
                tick.set_bbox(dict(fc='white',ec='none',pad=.1))
        panel(ax,tag)
        ax.texts[-1].set_position((.105,.84))
    axes[-1].set(xlim=(0,100),xticks=[0,20,40,60,80,100],xlabel='Time (s)')
    method_key(f,3);save(f,'torque')
def intensity():
    z=input_data('Learn');t=z[:,0]
    v=.01*np.cos(.1*t);w=.01*np.sin(.1*t)
    wd=np.c_[v,-w,-v];j=np.array([[20,2,.9],[2,17,.5],[.9,.5,15]])
    ff=np.c_[-.1*w,-.1*v,.1*w]@j+np.cross(wd,wd@j)
    extra=z[:,5:8]-ff-z[:,17:20]
    f,(a,b)=plt.subplots(2,1,figsize=(3.47,3.03),sharex=True)
    f.subplots_adjust(left=.217,right=.96,top=.9,bottom=.15,hspace=.18)
    for i,(co,label) in enumerate(zip([blue,black,red],['x axis','y axis','z axis'])):
        a.plot(t,z[:,14+i],lw=.85,color=co,label=label)
        b.plot(t,1000*extra[:,i],lw=.9,color=co)
    a.set(ylim=(.978,.001+1),yticks=[.98,.99,1],ylabel='Variable learning\nintensity $k_{1,i}$')
    b.set(ylim=(-25,25),yticks=[-20,0,20],ylabel='Memory torque\n$z_i-r_i$ (mN m)',xlabel='Time (s)',xlim=(0,100))
    for y in [-20.371892,20.371892]:b.axhline(y,color=gray,lw=.73,ls='-')
    for ax in (a,b):
        ax.yaxis.label.set_verticalalignment('center')
        ax.yaxis.set_label_coords(-.211,.50)
        ax.yaxis.label.set_fontsize(8.55)
    panel(a,'a',False);panel(b,'b',False)
    a.texts[-1].set_position((.91,.55))
    b.texts[-1].set_position((.03,.81))
    legend(f,3);save(f,'history')
def paired():
    with (home/'validation'/'paired.csv').open() as fh:r=list(csv.DictReader(fh))
    f,(a,b)=plt.subplots(1,2,figsize=(3.47,2.1))
    f.subplots_adjust(left=.152,right=.957,top=.836,bottom=.231,wspace=.48)
    for name,color,m,label in [('Hold',blue,'o','ET-ZOH'),('PI',black,'^','ET-PI'),('Learn',red,'s','ET-SLC (proposed)')]:
        vals=[p for p in r if p['method']==name]
        x=np.array([float(v['packets']) for v in vals])
        for t,y in [(a,[1000*float(v['tail_rms']) for v in vals]),(b,[float(v['energy']) for v in vals])]:
            t.scatter(x,y,s=7,facecolors='none',edgecolors=color,marker=m,lw=.68,label=label,alpha=.85)
            t.set(xlim=(193,242),xticks=[200,220,240],xlabel='Packets')
    a.set(ylim=(0,46),yticks=[0,10,20,30,40],ylabel='RMS (mdeg)')
    b.set(ylim=(7,11),yticks=[7,8,9,10,11],ylabel=r'$J_u$ (N$^2$ m$^2$ s)')
    panel(a,'a');panel(b,'b')
    method_key(f,3);save(f,'paired')
if __name__=='__main__':
    design();response();torque();intensity();paired()
