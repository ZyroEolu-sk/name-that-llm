"""Emit one read-only training progress sample per minute; never change training."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,fcntl,json,os,time
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/augmentation_no_glm_v1'
def read(p,default=None):
 try:return json.loads(p.read_text())
 except FileNotFoundError:return default

def snapshot():
 state=read(OUT/'gpu_state.json',{})
 record=dict(utc=datetime.now(timezone.utc).isoformat(),phase=state.get('phase'),variant=state.get('variant'),arms={})
 for variant in ['natural','balanced']:
  folder=OUT/variant;s=read(folder/'state.json',{});history=read(folder/'encoder/history.json',[]);complete=read(folder/'encoder/complete.json')
  record['arms'][variant]={k:s[k] for k in ['phase','step','max_steps','loss','session_seconds','peak_gib','utc'] if k in s}
  if history:
   best=max(history,key=lambda r:(r['balanced_accuracy'],-r['cross_entropy']))
   record['arms'][variant].update(last_development_step=history[-1]['step'],last_development_ba=history[-1]['balanced_accuracy'],best_development_step=best['step'],best_development_ba=best['balanced_accuracy'])
  if complete:record['arms'][variant].update(complete=True,selected_step=complete['selected_step'],best_development_ba=complete['best_development_ba'])
 launch=read(OUT/'launch.json',{});cmd=Path('/proc')/str(launch.get('pid',-1))/'cmdline'
 record['trainer_alive']=cmd.exists() and bool(cmd.read_bytes())
 record['independent_audit']=read(OUT/'independent_audit.json')
 record['finalizer']=read(OUT/'finalizer_state.json',{})
 record['error']=read(OUT/'error.json')
 return record

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--interval',type=int,default=60);args=parser.parse_args()
 with (OUT/'minute_monitor.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  (OUT/'minute_monitor_launch.json').write_text(json.dumps(dict(pid=os.getpid(),interval_seconds=args.interval,utc=datetime.now(timezone.utc).isoformat(),script=str(Path(__file__))),indent=2)+'\n')
  while True:
   start=time.monotonic();record=snapshot();line=json.dumps(record,ensure_ascii=False)
   p=OUT/'minute_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(line+'\n');tmp.replace(p)
   with (OUT/'minute_status.jsonl').open('a') as f:f.write(line+'\n')
   print(line,flush=True)
   if record['error'] or record['independent_audit'] is not None:break
   if not record['trainer_alive'] and record['phase']!='complete':break
   time.sleep(max(0,args.interval-(time.monotonic()-start)))
if __name__=='__main__':main()
