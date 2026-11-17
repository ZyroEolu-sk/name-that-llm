"""Scheduling dependency only: wait for the existing Solar campaign to finish."""
import fcntl,json,os,time
from pathlib import Path
from datetime import datetime,timezone
SOLAR=Path('/home/sheng/proyectos/filament-segmentation-2026')
RUN=SOLAR/'runs/mitb2-20261114'

def eligible(state,report_exists,gpu_lock_exists,controller_busy):
    return state.get('phase')=='comparison_complete' and report_exists and not gpu_lock_exists and not controller_busy

def wait_for_solar(out):
    with (out/'solar_priority.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=json.loads((RUN/'status.json').read_text()) if (RUN/'status.json').exists() else {}
            busy=False
            if (RUN/'controller.lock').exists():
                with (RUN/'controller.lock').open('r') as lock:
                    try: fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    except BlockingIOError: busy=True
            ready=eligible(state,(RUN/'report.json').exists(),(SOLAR/'runs/GPU_LOCK').exists(),busy)
            row=dict(phase='solar_priority_satisfied' if ready else 'waiting_for_solar_priority',pid=os.getpid(),
                     utc=datetime.now(timezone.utc).isoformat(),solar_phase=state.get('phase'),solar_pid=state.get('pid'),
                     solar_controller_busy=busy,solar_status=str(RUN/'status.json'),
                     policy='Solar completion required; failure or missing state does not bypass priority')
            tmp=out/'state.json.tmp';tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(out/'state.json')
            print(json.dumps(row),flush=True)
            if ready:return
            time.sleep(30)
