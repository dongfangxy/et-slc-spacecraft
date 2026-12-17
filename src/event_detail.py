"""Event-scale check for Case C, using the original clocks and full-resolution traces.
Usage: python -B event_detail.py STUDY_DIRECTORY NEW_OUTPUT_DIRECTORY
"""
import csv
from pathlib import Path
import sys
import numpy as np
from plot import input_data,pi_requests,plt,black,red,home,out

def main():
    pi=input_data("PI")
    slc=input_data("Learn")
    t=pi[:,0]
    assert np.array_equal(t,slc[:,0])
    jp=np.flatnonzero((t>=95)&(pi[:,20]==1))
    js=np.flatnonzero((t>=95)&(slc[:,20]==1))
    assert len(jp)==len(js)==6
    assert np.max(np.abs(slc[js,17:20]-slc[js-1,17:20]))<1e-13
    # PI holds r. Both left and right limits use nominal torque evaluated at the event.
    change=pi[jp,17:20]-pi[jp-1,17:20]
    post=pi[jp,8:11]
    pre=post-change
    tp,up=pi_requests(pi)
    ix=np.searchsorted(tp,t[jp])
    assert np.all(tp[ix+1]==t[jp])
    np.testing.assert_allclose(up[ix],pre,atol=1.e-14,rtol=0)
    np.testing.assert_allclose(up[ix+1],post,atol=1.e-14,rtol=0)
    assert np.max(np.abs(1000*change)).round(2)==3.70
    with (out/'pi_jumps.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['time_s']+[f'{k}_{axis}_mNm' for k in ('before','after','jump') for axis in 'xyz'])
        for i,j in enumerate(jp):w.writerow([t[j],*np.round(1000*np.r_[pre[i],post[i],change[i]],8)])
    fig,(a,b,c)=plt.subplots(3,1,figsize=(6.3,5.05),height_ratios=(1,1,1))
    fig.subplots_adjust(left=.135,right=.97,top=.9,bottom=.098,hspace=.4)
    v=a.inset_axes([.395,.637,.548,.32])
    for ax in (a,b,c,v):
        ax.grid(True)
    for xt,xtor,co,label in [(tp,up[:,0],black,'ET-PI'),(t,slc[:,8],red,'ET-SLC')]:
        a.plot(xt,xtor,lw=1.24,color=co,label=label)
        end=xt>=95
        v.plot(xt[end],xtor[end]*1000,lw=1.1,color=co)
        local=(xt>=95.04)&(xt<=95.36)
        b.plot(xt[local],xtor[local]*1000,lw=1.3,color=co)
    for z,co in [(pi,black),(slc,red)]:
        local=(t>=95.04)&(t<=95.36)
        c.plot(t[local],z[local,11]*1000,lw=1.3,color=co)
    a.set(xlim=(0,100),ylim=(-1.12,1.18),xticks=range(0,101,20),ylabel='Request, x\n(N m)')
    a.axvspan(95,100,color='0.85',alpha=.45)
    v.set(xlim=(95,100),xticks=[95,96,97,98,99,100],ylim=(4,17),yticks=[6,15])
    v.set_xticklabels(['95','96','97','98','99','100 s'])
    v.set_ylabel('mN m',labelpad=1.3,fontsize=8.3)
    v.axvspan(95.04,95.36,color='#e9e9e9')
    v.tick_params(labelsize=8.1,pad=1)
    b.plot(t[jp[0]],pre[0,0]*1000,marker='o',mec=black,mfc='white',ms=4)
    b.plot(t[jp[0]],post[0,0]*1000,marker='o',mec=black,mfc=black,ms=4)
    b.text(95.089,7.1,'ET-PI jump\n3.698 mN m',fontsize=8.8,va='center')
    b.annotate('ET-SLC transition\n20 ms',xy=(95.251,9.1),xytext=(95.222,6.5),
               fontsize=8.8,va='center',ha='left',arrowprops=dict(arrowstyle='->',lw=.8,color=red,shrinkB=2.5))
    for ax in b,c:
        ax.set(xlim=(95.04,95.36),xticks=np.arange(9504,9537,4)/100.,ylim=(4.35,10.68),yticks=[5,7,9])
        ax.ticklabel_format(style='plain',useOffset=False)
        ax.axvline(t[jp[0]],color='0.59',lw=.85,ls=':',zorder=0)
        ax.axvspan(t[js[0]],t[js[0]]+.02,alpha=.08,color=red)
    b.set_ylabel('Request, x\n(mN m)')
    c.set(ylabel='Delivered torque, x\n(mN m)',xlabel='Time (s)')
    for ax,tag in zip((a,b,c),'abc'):
        ax.text(.018 if tag!='a' else .14,.88,'('+tag+')',fontweight='bold',transform=ax.transAxes)
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,fontsize=10)
    fig.savefig(out/'event_detail.png',dpi=180)
    fig.savefig(out/'event_detail.pdf',metadata={'CreationDate':None,'ModDate':None})
if __name__=='__main__':main()
