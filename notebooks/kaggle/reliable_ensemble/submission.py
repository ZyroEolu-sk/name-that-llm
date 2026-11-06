"""Journal one explicitly authorized code submission, or observe that submission.

This administrative client runs locally in Conda kaggle. It never runs a model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest


KERNEL = 'kai0806dr/name-that-llm-reliable-private-ensemble'
COMPETITION = 'name-that-llm'


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'observe'])
    parser.add_argument('--version', type=int, default=1)
    parser.add_argument('--journal', type=Path, default=Path('reports/submissions/reliable-ensemble-result.json'))
    parser.add_argument('--preflight-dir', type=Path, default=Path('outputs/improvement_20261027/final_output'))
    args = parser.parse_args()
    api = KaggleApi()
    api.authenticate()
    if args.action == 'submit':
        if args.journal.exists():
            raise SystemExit('Submission journal exists. Reconcile it before any additional submission.')
        remote_dir = Path('outputs/improvement_20261027/final_remote')
        api.kernels_pull(KERNEL, path=str(remote_dir), metadata=True, quiet=True)
        metadata = json.loads((remote_dir / 'kernel-metadata.json').read_text())
        assert metadata['is_private'] is True, 'The notebook must remain private'
        assert metadata['enable_internet'] is False
        status = api.kernels_status(KERNEL + '/' + str(args.version))
        assert getattr(status.status, 'name', str(status.status)).upper() == 'COMPLETE', str(status)
        with api.build_kaggle_client() as client:
            request = ApiListKernelSessionOutputRequest()
            request.user_name, request.kernel_slug = KERNEL.split('/')
            request.version_label = 'v' + str(args.version)
            request.page_size = 200
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            files = {file.file_name for file in response.files}
        assert 'submission.parquet' in files
        assert 'reliable_ensemble/run_summary.json' in files
        summary_file = args.preflight_dir / 'reliable_ensemble/run_summary.json'
        summary = json.loads(summary_file.read_text())
        assert summary['status'] == 'complete' and summary['is_private'] is True
        assert summary['rows'] == 3 and summary['atlas']['processed_rows'] == 3
        assert summary['atlas']['artifacts_verified']
        domain_note = 'validated domain SVC 50/50' if summary['domain_component_used'] else 'historical SVC unchanged'
        message = (f'Reliable v{args.version}: Target60 + uncertainty-weighted ATLAS; {domain_note}. '
                   'Private offline inference. Full-ensemble accuracy awaits Kaggle scoring; no OOF claim.')
        assert len(message) <= 200
        historical = api.competition_submissions(COMPETITION)
        scored = [s for s in historical if s.public_score not in (None, '')]
        best = max(scored, key=lambda s: float(s.public_score))
        # The journal is written before the network mutation. On ambiguous
        # network failure, observe/reconcile instead of submitting twice.
        record = {
            'competition': COMPETITION, 'kernel': KERNEL, 'kernel_version': args.version,
            'notebook_url': 'https://www.kaggle.com/code/' + KERNEL,
            'is_private_verified': True, 'submission_file': 'submission.parquet',
            'status': 'REQUESTED', 'requested_at_utc': now(), 'message': message,
            'previous_best_public_score': float(best.public_score), 'previous_best_submission_ref': best.ref,
            'task_reference_public_score': .626,
            'full_ensemble_validation': None, 'preflight': str(summary_file),
            'domain_component_used': summary['domain_component_used'],
            'submission_count_this_journal': 0,
        }
        assert not any(s.description == message for s in historical), 'Matching submission already exists'
        args.journal.parent.mkdir(parents=True, exist_ok=True)
        with args.journal.open('x') as stream:
            json.dump(record, stream, indent=2)
        try:
            result = api.competition_submit_code(file_name='submission.parquet', message=message,
                                                 competition=COMPETITION, kernel=KERNEL,
                                                 kernel_version=args.version, quiet=True)
        except Exception as error:
            record.update(status='REQUEST_ERROR_RECONCILE_BEFORE_RETRY', error=str(error),
                          error_type=type(error).__name__)
            if getattr(error, 'response', None) is not None:
                record['http_status'] = error.response.status_code
                record['api_error_body'] = error.response.text[:4000]
            save(args.journal, record)
            raise
        record.update(status='SUBMITTED', submission_ref=result.ref,
                      response_message=result.message, submitted_at_utc=now(),
                      submission_count_this_journal=1)
        save(args.journal, record)
    else:
        record = json.loads(args.journal.read_text())
        submissions = api.competition_submissions(COMPETITION)
        if record.get('submission_ref'):
            matches = [s for s in submissions if s.ref == record['submission_ref']]
        else:
            matches = [s for s in submissions if s.description == record['message']]
        assert len(matches) == 1, 'No unique matching submission; do not retry blindly'
        result = matches[0]
        record.update(submission_ref=result.ref, status=getattr(result.status, 'name', str(result.status)).upper(),
                      last_observed_at_utc=now(), error_description=result.error_description,
                      submission_url=result.url)
        for key in ['public_score', 'private_score']:
            value = getattr(result, key)
            record[key] = None if value in (None, '') else float(value)
        if record['status'] == 'COMPLETE' and record['public_score'] is not None:
            record.update(improved_previous_best=record['public_score'] > record['previous_best_public_score'],
                          improved_task_reference=record['public_score'] > .626,
                          gain_vs_previous_best=record['public_score'] - record['previous_best_public_score'],
                          improvement_percentage_points=100 * (record['public_score'] - .626),
                          completed_at_utc=now())
        save(args.journal, record)
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
