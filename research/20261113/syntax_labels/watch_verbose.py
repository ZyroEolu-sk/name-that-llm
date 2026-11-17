"""Print the most recent persisted verbose every five minutes until completion."""
import datetime
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[3]
def snapshot():
    print('\nVERBOSE',datetime.datetime.now().astimezone().isoformat(timespec='seconds'),flush=True)
    for campaign in ['pos_labels_v1','syntax_labels_v1']:
        out=ROOT/'outputs'/campaign
        state_path=out/'state.json'
        if state_path.exists():
            state=json.loads(state_path.read_text())
            if state.get('status')=='training':
                h=out/state['condition']/f"{state['arm']}_seed{state['seed']}"/'history.json'
                if h.exists():
                    row=json.loads(h.read_text())[-1]
                    print(json.dumps(dict(campaign=campaign,condition=state['condition'],arm=state['arm'],seed=state['seed'],**row)),flush=True)
                else:print(json.dumps(dict(campaign=campaign,**state)),flush=True)
            else:print(json.dumps(dict(campaign=campaign,**state)),flush=True)
        else:
            p=out/'features_state.json'
            if not p.exists():p=out/'execution_state.json'
            if p.exists():print(json.dumps(dict(campaign=campaign,**json.loads(p.read_text()))),flush=True)
    report=ROOT/'reports/syntax_labels_execution_20261113.json'
    if report.exists():
        record=json.loads(report.read_text())
        if record.get('status')=='complete':
            print('FINAL_RESULTS',json.dumps(record),flush=True);return True
    return False

while True:
    if snapshot():break
    time.sleep(300)
