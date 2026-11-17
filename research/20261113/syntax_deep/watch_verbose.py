"""User-requested one-minute verbose, including GPU and plateau diagnostics."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import time
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/syntax_deep_v2';OUT.mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(p.read_text()) if p.exists() else None
while True:
    now=dt.datetime.now(dt.timezone.utc)
    report=dict(local_time=now.astimezone().isoformat(timespec='seconds'))
    state=read(OUT/'state.json')
    if state and state.get('status')=='training':
        report['phase']='training';report['state']=state
        folder=OUT/state['condition']/f"{state['arm']}_seed{state['seed']}"
        history=read(folder/'history.json') or []
        if history:
            report['latest_verbose']=history[-1]
            best=max(history,key=lambda x:(x['dev_ba'],-x['dev_ce'],-x['step']))
            report['best_checkpoint']=dict(step=best['step'],dev_ba=best['dev_ba'],dev_accuracy=best['dev_accuracy'],dev_ce=best['dev_ce'])
            if len(history)>1:report['seconds_per_step_last_interval']=(history[-1]['elapsed_seconds']-history[-2]['elapsed_seconds'])/(history[-1]['step']-history[-2]['step'])
        report['head']='768→384→192→96→18; dropout 0.25'
        report['stop_policy']=dict(every_steps=60,patience=8,lr_reductions=3,min_delta_pp=.2,max_steps=12000)
        report['holdout']= 'Not evaluated for this active fit'
    else:
        feature=read(ROOT/'outputs/syntax_labels_v1/features_state.json')
        execution=read(ROOT/'outputs/syntax_labels_v1/feature_execution_state.json')
        report['phase']='syntax_preparation' if not feature or feature.get('status')!='complete' else 'waiting_or_preflight'
        report['features']=feature
        if execution:
            report['feature_execution']={k:v for k,v in execution.items() if k!='error'}
            if 'error' in execution:report['feature_execution']['error_tail']=execution['error'][-700:]
        report['execution']=read(OUT/'execution_state.json')
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks.sm','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
        report['gpu']=gpu.stdout.strip()
    except Exception as e:report['gpu_error']=repr(e)
    final=read(OUT/'results.json')
    if final:report['completed_results']=final
    line=json.dumps(report,ensure_ascii=False)
    with (OUT/'verbose_minute.jsonl').open('a') as f:f.write(line+'\n')
    print(line,flush=True)
    if final and final.get('status')=='complete':break
    time.sleep(60)
