"""Check plots against Case C traces. No dynamics or raw files are modified."""
import sys,csv,math
from pathlib import Path
import numpy as np
from plot import actuator_cost, relative_actuator_cost, pi_requests
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'data'
methods={'Hold':'ET-ZOH','PI':'ET-PI','Learn':'ET-SLC','Clock':'Time-SLC'}
def channel_start(x):
    return math.fsum(v*v for v in x[:40,11:14].flat)*.001

def main():
    with (root/'results'/'baseline.csv').open() as file:
        baseline={a['method']:a for a in csv.DictReader(file) if a['profile']=='2'}
    rows=[]
    for key,label in methods.items():
        z=np.load(root/'results'/('trace_2_'+key+'.npz'))['trace']
        t=z[:,0];dt=t[1]-t[0]
        assert np.allclose(t,np.arange(100000)*.001,rtol=0,atol=1e-12)
        assert np.max(abs(z[:,5:8]-np.clip(z[:,8:11],-1.,1.)))<1e-11
        issued=math.fsum(float(x)**2 for x in z[:,5:8].flat)*dt
        assert abs(issued-float(baseline[key]['energy']))<1e-10
        tj,cost=actuator_cost(z)
        assert len(cost)==len(t)+1 and cost[0]==0 and abs(tj[-1]-100.)<1e-10
        assert (np.diff(cost)>=0.).all()
        # Integrate each motor channel independently with compensated summation.
        channel=dt*np.array([math.fsum(float(v)**2 for v in z[:,j]) for j in (11,12,13)])
        assert abs(cost[-1]-channel.sum())<1e-10
        angle=float(np.sqrt(np.mean(z[:,1]**2)))
        rate=float(np.sqrt(np.mean(np.sum(np.square(z[:,2:5]),axis=1))))
        assert abs(angle-float(baseline[key]['angle_rms']))<1e-10
        assert abs(rate-float(baseline[key]['rate_rms']))<1e-10
        if key=='Hold':
            hold=z
            base=cost
            assert np.flatnonzero(base==0).tolist()==[0,1]
        tt,ratio=relative_actuator_cost(z,base)
        assert np.array_equal(tj,tt) and np.isnan(ratio[:2]).all()
        assert np.isfinite(ratio[2:]).all()
        assert np.allclose(ratio[2:]*base[2:],cost[2:],rtol=1e-12,atol=0.)
        # Cross-check every step with the three motor channels summed separately.
        by_axis=np.cumsum(z[:,11:14]**2,axis=0).sum(axis=1)*dt
        if key=='Hold':ref_by_axis=by_axis
        np.testing.assert_allclose(ratio[2:],by_axis[1:]/ref_by_axis[1:],rtol=1e-11,atol=0.)
        if key!='Clock':
            showing=tt>=.04
            assert tt[showing][0]==.04
            assert ratio[showing].min()>=.10 and ratio[showing].max()<=1.15
            assert np.allclose(ratio[showing][0],channel_start(z)/channel_start(hold),rtol=1e-11)
            close=ratio[(tt>=1)&(tt<=10)]
            assert close.min()>=.935 and close.max()<=1.085
        plot_time,requested=pi_requests(z) if key=='PI' else (t,z[:,8:11])
        for j in range(3):
            h=.04  # First check in Case C, distinct from the numerical step.
            mask=(t>=h)&(t<=2.)
            assert t[mask][0]==h and t[mask][-1]==2. and mask.sum()==1961
            bounds=[(h,2,*[(.75,1.05),(-1.05,-.75),(.15,1.07)][j]),
                    (3,8,-.35,.95) if j==1 else (3,8,-.93,.37)]
            if key!='Hold':
                lo,hi=[(4.,17.),(19.,28.),(-17.,-8.)][j]
                bounds.append((95.,100.,lo/1000,hi/1000))
            for a,b,ylo,yhi in bounds:
                yd=requested[(plot_time>=a)&(plot_time<=b),j]
                assert yd.min()>=ylo and yd.max()<=yhi
        rows.append((label,angle,rate,issued,*channel,cost[10000],cost[80000],cost[90000],cost[-1],ratio[-1]))
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(('method','angle_rms_deg','rate_rms_rad_s','Ju_100','Ja_x_100','Ja_y_100','Ja_z_100','Ja_10','Ja_80','Ja_90','Ja_100','Ja_ratio_vs_ET_ZOH','reduction_of_Ja_100_with_ET_SLC_percent'))
    for row in rows:w.writerow((*row,100*(1-rows[2][-2]/row[-2])))
if __name__=='__main__':main()
