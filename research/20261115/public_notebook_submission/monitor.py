"""Observe the private upstream reproduction and submit its exact version once."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/public_notebook_submission_20261115'
REPORT = ROOT / 'reports/public_notebook_submission_20261115.json'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'monitor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads(REPORT.read_text())
    api = KaggleApi()
    api.authenticate()

    def save(status, **extra):
        state.update(status=status, pid=os.getpid(), updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(), **extra)
        temp = REPORT.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(REPORT)
        print(json.dumps(dict(status=status, **extra)), flush=True)

    try:
        if state.get('submission_request') == 'requesting':
            raise RuntimeError('Uncertain submission; reconcile competition history before another request')
        if not state.get('submission_ref'):
            while True:
                remote = str(api.kernels_status(state['kernel']).status).upper()
                save('waiting_kernel', remote_status=remote)
                if 'COMPLETE' in remote:
                    break
                if any(word in remote for word in ('ERROR', 'FAIL', 'CANCEL')):
                    api.kernels_output(state['kernel'], str(OUT/'failure'), file_pattern=r'(?!)', quiet=True)
                    raise RuntimeError('Remote notebook failed: ' + remote)
                time.sleep(30)
            api.kernels_output(state['kernel'], str(OUT/'output'), file_pattern=r'(submission[.]parquet|pngy_v8_mode[.]json)$', quiet=True)
            files = list((OUT/'output').rglob('submission.parquet'))
            assert len(files) == 1
            sub = pd.read_parquet(files[0])
            test = pd.read_csv(ROOT/'data/test.csv', dtype=str)
            labels = set(pd.read_csv(ROOT/'data/train.csv', dtype=str).model)
            assert sub.columns.tolist() == ['id', 'model'] and sub.id.is_unique
            assert sub.id.astype(str).tolist() == test.id.tolist()
            assert sub.model.notna().all() and set(sub.model) <= labels
            # The unchanged upstream deliberately uses dummy labels on public smoke rows.
            # Code submission reruns the full pipeline on hidden test, rather than uploading these labels.
            save('submitting_code', submission_request='requesting', public_smoke_rows=len(sub))
            response = api.competition_submit_code(
                file_name='submission.parquet', competition='name-that-llm', kernel=state['kernel'],
                kernel_version=state['version'], quiet=True,
                message='User-requested unchanged reproduction of pengyipeng1/0-687-it-actually-works; original credits retained. Current upstream exploratory residual; title score unverified. Offline code rerun.').to_dict()
            (OUT/'submission_response.json').write_text(json.dumps(response, indent=2)+'\n')
            assert response.get('ref'), response
            save('submitted', submission_request='accepted', submission_ref=response['ref'])
        while True:
            entries = api.competition_submissions('name-that-llm')
            matches = [x for x in entries if str(x.ref) == str(state['submission_ref'])]
            assert len(matches) == 1
            entry = matches[0]
            row = entry.to_dict()
            row.update(status=str(entry.status), publicScore=entry.public_score,
                       privateScore=entry.private_score)
            (OUT/'submission_status.json').write_text(json.dumps(row, indent=2, default=str)+'\n')
            status = str(row.get('status', '')).upper()
            save('competition_running', submission_status=row)
            if 'COMPLETE' in status:
                save('complete', submission_status=row)
                return
            if any(word in status for word in ('ERROR', 'FAIL', 'CANCEL')):
                save('competition_failed', submission_status=row)
                return
            time.sleep(60)
    except Exception as exc:
        save('error', error=repr(exc), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
