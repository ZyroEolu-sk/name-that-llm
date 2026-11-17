"""Stop the old four-arm driver immediately after its already active arm is durable."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/remaining_ideas_20261115'
PID=28180
FOLDER=ROOT/'outputs/syntax_cnn_v1/hybrid_head/syntax_seed44'


def main():
    while not (FOLDER/'complete.json').exists():
        p=Path(f'/proc/{PID}/cmdline')
        if not p.exists():raise RuntimeError('Active child exited before arm completed; inspect checkpoint')
        assert b'remaining_ideas/run_notebook.py' in p.read_bytes()
        time.sleep(.2)
    record=json.loads((FOLDER/'complete.json').read_text())
    for name,key in [('selected.pt','checkpoint_sha256'),('heldout.npz','heldout_sha256')]:
        with (FOLDER/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==record[key]
    path=Path(f'/proc/{PID}/cmdline')
    if path.exists():
        assert b'remaining_ideas/run_notebook.py' in path.read_bytes()
        os.kill(PID,signal.SIGTERM)
    report=dict(status='active_arm_complete_remaining_arms_deferred',pid=PID,utc=dt.datetime.now(dt.timezone.utc).isoformat(),completed_arm='syntax',complete_record=record,reason='User requested one representative per idea; completed deep-syntax arm is matched CNN control',checkpoint_and_predictions_verified=True)
    (OUT/'active_narrowing.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
