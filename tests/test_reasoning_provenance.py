"""Reasoning provenance must reflect the run, not a default in user config."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import generate_codex_batch as codex
from tools import generate_claude_batch as claude


class ReasoningProvenanceTests(unittest.TestCase):
    def test_rollout_effort_is_observed_and_conflicts_are_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rollout.jsonl'
            path.write_text('\n'.join(json.dumps({'type': 'turn_context', 'payload': {
                'model': 'gpt-5.6-sol', 'effort': effort}}) for effort in ['high', 'low']))
            parsed = codex.parse_rollout(path)
        self.assertEqual(parsed['configured_models'], ['gpt-5.6-sol'])
        self.assertEqual(parsed['configured_efforts'], ['high', 'low'])

    def test_wrong_reasoning_level_cannot_be_accepted(self):
        r = {'turn_completed': True, 'n_agent_messages': 1, 'model': 'gpt-5.6-sol',
             'configured_models': ['gpt-5.6-sol'], 'provider_ids': ['openai'],
             'response_id': 'msg_test', 'configured_efforts': ['high'],
             'generation_parameters': {'requested_reasoning_effort': 'low'}}
        self.assertIn('reasoning_effort_mismatch', codex.identity_problems(r))
        r['configured_efforts'] = ['low']
        self.assertEqual(codex.identity_problems(r), [])

    def test_both_cli_commands_set_low_explicitly_without_model_fallback(self):
        cmd = codex.cli_command('codex', 'gpt-5.6-sol', 'prompt', Path('/tmp/system.txt'), 'low')
        self.assertIn('model_reasoning_effort="low"', cmd)
        self.assertEqual(cmd[cmd.index('-m') + 1], 'gpt-5.6-sol')
        with tempfile.TemporaryDirectory() as tmp, patch.object(claude.subprocess, 'run',
                return_value=SimpleNamespace(returncode=0, stderr=b'')) as call:
            claude.run_cli('claude-opus-5', 'prompt', Path(tmp) / 'raw.jsonl', 'claude', 'low')
        cmd = call.call_args.args[0]
        self.assertEqual(cmd[cmd.index('--effort') + 1], 'low')
        self.assertEqual(cmd[cmd.index('--model') + 1], 'claude-opus-5')
        self.assertNotIn('--fallback-model', cmd)


if __name__ == '__main__':
    unittest.main()
