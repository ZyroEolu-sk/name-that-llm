"""Two additional bounded lanes; existing supervisor handles subsequent retries."""
import datetime as dt,fcntl,json,os,subprocess,time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from tools.retry_augmentation import pending
from tools.reviewed_pending import reviewed_pending,reviewed_block
OUT=ROOT/'reports/augmentation_resume_20261116';BASE=ROOT/'data/augmentation/pilot_v006_six_areas'
def main():
 lock=(OUT/'extra_collectors.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lanes=[['gemini-3.8-flash','gemini-3.1-pro-preview'],['glm-5.3','glm-5.3-flash']];active={};events=[]
 while any(lanes) or active:
  for lane,task in list(active.items()):
   if task['process'].poll() is not None:
    task['log'].close();events.append(dict(model=task['model'],exit_code=task['process'].returncode));del active[lane]
  for lane,models in enumerate(lanes):
   if lane in active or not models:continue
   model=models.pop(0);block=BASE/'blocked'/(model+'.json')
   if (ROOT/'data/augmentation/v006_retry.stop').exists():models.clear();events.append(dict(model=model,status='user_stop'));continue
   if (BASE/('.browser.'+model+'.runner.lock')).exists():events.append(dict(model=model,status='already_active'));continue
   if set(pending(BASE,model))-reviewed_pending(BASE,model):events.append(dict(model=model,status='unreviewed_pending'));continue
   if block.exists() and not reviewed_block(BASE,model):events.append(dict(model=model,status='blocked_defer_to_supervisor'));continue
   log=(OUT/('extra_'+model+'.log')).open('a')
   child=subprocess.Popen(['node',str(ROOT/'tools/expand_browser_augmentation.cjs'),model],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
   active[lane]=dict(process=child,model=model,log=log);events.append(dict(model=model,status='launched',pid=child.pid))
  record=dict(pid=os.getpid(),utc=dt.datetime.now(dt.timezone.utc).isoformat(),active={str(k):dict(model=v['model'],pid=v['process'].pid) for k,v in active.items()},remaining=lanes,events=events)
  temp=OUT/'extra_collectors_state.tmp';temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(OUT/'extra_collectors_state.json')
  if active or any(lanes):time.sleep(5)
if __name__=='__main__':main()
