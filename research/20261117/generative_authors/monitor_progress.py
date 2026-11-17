"""Read progress every minute without changing the training process or its frozen sources."""
from pathlib import Path
from datetime import datetime,timezone
import json,fcntl,os,time
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/generative_authors_v1'
def read(name,default=None):
 try:return json.loads((OUT/name).read_text())
 except FileNotFoundError:return default

def main():
 with (OUT/'minute_monitor.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  (OUT/'minute_monitor_launch.json').write_text(json.dumps(dict(pid=os.getpid(),script=str(Path(__file__)),interval_seconds=60,utc=datetime.now(timezone.utc).isoformat()),indent=2)+'\n')
  last_loss=None
  while True:
   started=time.monotonic();state=read('state.json',{});launch=read('launch.json',{});cmd=Path('/proc')/str(launch.get('pid',-1))/'cmdline'
   command=cmd.read_bytes().replace(b'\0',b' ').decode() if cmd.exists() else ''
   alive=bool(command) and all(str(arg) in command for arg in launch.get('command',[]))
   if 'loss' in state:last_loss=state['loss']
   completed=list((OUT/'authors').glob('*/complete.json'));dev=read('development_metrics.json',{});error=read('error.json')
   report=dict(utc=datetime.now(timezone.utc).isoformat(),trainer_alive=alive,authors_completed=len(completed),authors_total=18,latest_state=state,last_training_loss=last_loss,development_accuracy=dev.get('accuracy'),accuracy_available=bool(dev),error=error)
   p=OUT/'minute_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(p)
   with (OUT/'minute_status.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
   print(json.dumps(report),flush=True)
   if error or not alive or state.get('phase')=='complete':return
   time.sleep(max(0,60-(time.monotonic()-started)))
if __name__=='__main__':main()
