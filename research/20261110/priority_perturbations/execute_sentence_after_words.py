"""Run the additional sentence notebook after the two already-started word trials."""
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'outputs/priority_word_perturbations_v1'
lock = (OUT/'sentence_waiter.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while True:
    state = json.loads((OUT/'execution_state.json').read_text())
    if state['status'] == 'error':
        raise RuntimeError('Earlier priority trial failed; preserve pause and inspect it')
    if state['status'] == 'complete':
        break
    time.sleep(10)
# The first runner releases this lock only after finishing all its bookkeeping.
with (OUT/'execution.lock').open('a') as previous:
    fcntl.flock(previous,fcntl.LOCK_EX)
env = os.environ.copy()
env['NTL_PRIORITY_JOBS'] = json.dumps([['sentence_permutation','permutacion_frases']])
env['NTL_PRIORITY_STATE'] = 'sentence_execution_state'
subprocess.run(['/home/sheng/venvs/ml/bin/python','-u',str(Path(__file__).with_name('execute_notebooks.py'))],cwd=ROOT,env=env,check=True)
