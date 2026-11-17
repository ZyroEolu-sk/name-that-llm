import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import expand_augmentation as expansion
from tools import generate_claude_batch as claude


def claude_failure_preserves_provider_result(tmp_path):
    """Quota evidence must survive exhausting the single permitted attempt."""

    def failed_call(model, prompt, raw_path, cli_path, reasoning_effort=None):
        event = {'type': 'result', 'subtype': 'error_during_execution',
                 'is_error': True, 'api_error_status': 429,
                 'errors': ['Usage limit reached'], 'modelUsage': {}}
        raw_path.write_text(json.dumps(event) + '\n')
        return '2026-11-07T00:00:00+00:00', 1, 'Usage limit reached'

    with patch.object(claude, 'ROOT', tmp_path), patch.object(claude, 'MAX_ATTEMPTS', 1), \
            patch.object(claude.time, 'sleep', lambda _: None), patch.object(claude, 'run_cli', failed_call):
        record = claude.generate_one({'model': 'claude-sonnet-5', 'prompt_id': 'test',
            'prompt': 'Example', 'target_words': 60, 'topic': 'biology'},
            tmp_path / 'batch', 'batch', 'claude', reasoning_effort='low')
    assert record['is_error'] is True
    assert record['result_subtype'] == 'error_during_execution'
    assert record['attempts'][0]['api_error_status'] == 429
    assert record['requested_at'] == '2026-11-07T00:00:00+00:00'
    assert claude.identity_problems(record)


def unknown_call_is_not_resent_or_followed_by_more_calls(tmp_path):
    for name in ['requests', 'responses', 'raw', 'blocked']:
        (tmp_path / name).mkdir()
    model = 'gpt-5.6-sol'
    jobs = [{'id': f'{model}__p{i}', 'model': model, 'domain': 'biology',
             'prompt_id': f'p{i}', 'route': 'codex-cli'} for i in range(2)]
    plan = {'models': [model], 'jobs': jobs}
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    calls = []

    def interrupted(job):
        calls.append(job['id'])
        (tmp_path / 'requests' / (job['id'] + '.json')).write_text(json.dumps(job))
        raise TimeoutError('Outcome cannot be determined')

    with patch.object(expansion, 'OUT', tmp_path), patch.object(expansion, 'forbidden', lambda: set()), \
            patch.object(expansion, 'prepare', lambda: plan), patch.object(expansion, 'collect_cli', interrupted):
        expansion.run_cli(workers=1, max_per_model=2, models=[model])
        assert calls == [jobs[0]['id']]
        assert not list((tmp_path / 'responses').glob('*.json'))
        assert json.loads((tmp_path / 'blocked' / (model + '.json')).read_text())['pending_id'] == jobs[0]['id']
        try:
            expansion.run_cli(workers=1, max_per_model=2, models=[model])
        except AssertionError as error:
            assert 'Inspect pending' in str(error)
        else:
            raise AssertionError('An unknown pending call was allowed to resume.')
        assert calls == [jobs[0]['id']]


class ExpansionTests(unittest.TestCase):
    def test_selector_menu_is_not_an_observed_effort(self):
        record = expansion.reasoning_evidence({
            'observed_reasoning_effort': 'High\nLow\nMedium\nHigh',
            'requested_reasoning_effort': 'low', 'interface': 'aistudio-browser'})
        self.assertIsNone(record['observed_reasoning_effort'])
        self.assertEqual(record['reasoning_observation_raw'], 'High\nLow\nMedium\nHigh')
        self.assertTrue(record['reasoning_evidence_status'].startswith('ambiguous_'))

    def test_failed_provider_result_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            claude_failure_preserves_provider_result(Path(directory))

    def test_unknown_call_never_resent(self):
        with tempfile.TemporaryDirectory() as directory:
            unknown_call_is_not_resent_or_followed_by_more_calls(Path(directory))


if __name__ == '__main__':
    unittest.main()
