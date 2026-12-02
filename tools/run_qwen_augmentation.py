"""Run the paired local Qwen experiment and keep logs/status on disk."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/augmentation_v004/qwen14b_paired'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-for-download', action='store_true')
    parser.add_argument('--steps', type=int, default=300)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'experiment.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def state(phase, **extra):
        record = {'phase': phase, 'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  'pid': os.getpid(), 'steps_per_arm': args.steps, **extra}
        (OUT / 'status.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record), flush=True)
    # Esperamos la evidencia de la descarga antes de utilizar los pesos.
    marker = OUT.parent / 'base_provenance.json'
    if args.wait_for_download:
        start = time.monotonic()
        while not marker.exists():
            if time.monotonic() - start > 3600:
                state('blocked', reason='Base model download has not finished after one hour')
                return 1
            state('waiting_for_base_download')
            time.sleep(30)
    assert marker.exists(), 'Run download_qwen_trunk.py first'
    provenance = json.loads(marker.read_text())
    model_dir = Path(provenance['local_snapshot'])
    assert (model_dir / 'model.safetensors.index.json').exists()
    script = ROOT / 'tools/evaluate_qwen_augmentation.py'
    def run(phase, argv):
        state(phase)
        with (OUT / (phase + '.log')).open('a') as log:
            p = subprocess.Popen([sys.executable, '-u', str(script), *argv], cwd=ROOT,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                print(line, end='', flush=True); log.write(line); log.flush()
            rc = p.wait()
        if rc:
            state('failed', failed_phase=phase, returncode=rc, log=str(OUT / (phase + '.log')))
            raise RuntimeError(f'{phase} failed ({rc}); inspect its log')
    if not (OUT / 'experiment.json').exists(): run('prepare', ['prepare'])
    shared = ['--model-dir', str(model_dir)]
    run('smoke', ['train', '--arm', 'baseline', '--steps', '2', '--smoke', *shared])
    for arm in ['baseline', 'augmented']:
        run(arm, ['train', '--arm', arm, '--steps', str(args.steps), *shared])
    run('compare', ['compare'])
    state('complete', comparison=str(OUT / 'comparison.json'))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
