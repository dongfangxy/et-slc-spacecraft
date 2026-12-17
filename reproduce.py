"""Reproduce the paper in a new directory without altering archived results."""
from pathlib import Path
import argparse,subprocess,sys,os
here=Path(__file__).resolve().parent/'src'
def main():
    if not __debug__:
        sys.exit("Enable Python assertions and retry.")
    p=argparse.ArgumentParser(description="Reproduce all numerical experiments in a fresh directory.")
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    destination=args.output.resolve()
    if args.workers<1 or destination.exists():
        p.error("Use at least one worker and a new output directory.")
    destination.mkdir(parents=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',NUMBA_CACHE_DIR=str(destination/'jit'))
    def call(name,*argv,capture=None):
        print('Running',name,flush=True)
        r=subprocess.run([sys.executable,'-X','utf8','-B',str(here/(name+'.py')),*map(str,argv)],env=env,
                       check=True,stdout=subprocess.PIPE if capture else None,cwd=here)
        if capture:(destination/'proof'/capture).write_bytes(r.stdout)
    call('certificate',destination/'proof')
    call('study',destination/'results',args.workers)
    call('panel',destination/'validation',args.workers)
    call('audit_delivery',destination,destination/'delivery',args.workers)
    call('wheel_replay',destination,destination/'delivery'/'wheel_replay.json')
    call('plot',destination,destination/'figures')
    call('check_actuator_cost',destination,capture='actuator_cost.csv')
    call('event_detail',destination,destination/'detail')
    call('verify',destination,capture='independent.json')
    call('tables',destination,capture='tables.json')
    print('All checks passed:',destination)
if __name__=='__main__':main()
