"""Cross-check the printed tables against CSV and export full-precision paired statistics."""
from pathlib import Path
import math,csv,sys,json
import numpy as np
s=Path(__file__).parent
root=Path(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1]!='--tables-only' else s.parent/'data'
def read(path):
    with (root/path).open(encoding='utf-8') as f:return list(csv.DictReader(f))
cols=['packets','angle_rms','tail_rms','energy','tv']
def pair(m):
    rows=sorted([r for r in read('validation/paired.csv') if r['method']==m],key=lambda r:int(r['label']))
    assert list(map(lambda r:int(r['label']),rows))==list(range(64))
    return np.array([[float(r[x]) for x in cols] for r in rows])
def stats():
    learn=pair('Learn'); out={}
    for m in ['Hold','Join','Safe','PI','PIjoin','Learn']:
        x=pair(m)
        out[m]={k:dict(mean=float(v.mean()),minimum=float(v.min()),maximum=float(v.max()),
                   slc_smaller=int((learn[:,i]<v).sum()),slc_larger=int((learn[:,i]>v).sum()))
              for i,(k,v) in enumerate(zip(cols,x.T))}
    return out
def main():
    raw=read('results/baseline.csv')
    summary=stats()
    delivered=read('delivery/paired.csv')
    assert len(delivered)==384
    count=0
    for j in (0,1):
        with (s.parent/'data'/f'table{j+1}.csv').open(encoding='utf-8') as f:
            rows=list(csv.reader(f))[1:]
        assert len(rows)==(15,6)[j]
        for values in rows:
            if j==0:
                profile='ABC'.index(values.pop(0))
            key={'ET-SLC':'Learn','ET-ZOH':'Hold','ET-PI':'PI','ET-PI-J':'PIjoin','Time-SLC':'Clock'}.get(values[0],values[0])
            if j==0:
                r=next(r for r in raw if int(r['profile'])==profile and r['method']==key)
                nums=[float(r[k]) for k in ['packets','angle_rms','tail_rms','over_s','energy']]
            else:
                nums=[summary[key][k]['mean'] for k in cols]
                v=[float(d['Ja']) for d in delivered if d['method']==key]
                assert len(v)==64
                nums.insert(4,float(np.mean(v)))
            for txt,num in zip(values[1:],nums,strict=True):
                if j==0 and key=='VLI' and not txt:continue
                nd=len(txt.split('.')[1]) if '.' in txt else 0
                assert abs(float(txt)-num)<=.5000001*10**(-nd),(key,txt,num)
                count+=1
    assert count==110
    if '--tables-only' in sys.argv:
        print(json.dumps(dict(checked_cells=count,paired=summary),indent=2))
        return
    from engine import trial
    for r in raw:
        if r['profile']!='2':continue
        v,_=trial(method=r['method'],profile=2,dt=.001,ki=float(r['ki']))
        for k,val in v.items():
            assert math.isclose(val,float(r[k]),rel_tol=1e-9,abs_tol=1e-11),(r['method'],k)
    print(json.dumps(dict(checked_cells=count,paired=summary),indent=2))
if __name__=='__main__':main()
