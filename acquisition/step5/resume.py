"""Operational supervision only: retry known technical failures, never score outcomes."""
import os,sys,subprocess,time,json,re,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1];ROOT=R.parents[1];PY=ROOT/'.venv/bin/python'
def main():
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'}
    attempts=R/'operations'; idle_refusals=0
    while True:
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        p=attempts/f'controller-{stamp}.log'
        with p.open('x') as f:rc=subprocess.call([str(PY),'-B','-u',str(R/'code/controller.py'),'primary'],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
        with (R/'primary-controller.log').open('a') as f:f.write(p.read_text())
        with (attempts/'supervision.jsonl').open('a') as f:f.write(json.dumps({'log':p.name,'returncode':rc,'time':stamp})+'\n')
        if rc==0:break
        log=p.read_text()
        if 'in check_gpu' in log and 'int(fields[6])<=10' in log and 'AssertionError:' in log:
            idle_refusals+=1
            if idle_refusals>=30:break
            time.sleep(60);continue
        match=re.search(r'RuntimeError: Technical failure retained: (.+)',log)
        if match:
            a=Path(match.group(1));e=json.loads((a/'end.json').read_text());wl=(a/'worker.log').read_text()
            if e['returncode']==-6 and 'terminate called without an active exception' in wl and len(list(a.parent.glob('attempt-*')))<4:
                idle_refusals=0;time.sleep(60);continue
        break
    (R/'controller-exit.txt').write_text(str(rc)+'\n')
    return subprocess.call([str(PY),'-B',str(R/'code/finalize.py')],cwd=ROOT)
if __name__=='__main__':sys.exit(main())
