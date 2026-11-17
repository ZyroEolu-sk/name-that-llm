import json
from datetime import datetime,timezone,timedelta
from pathlib import Path
import tempfile
import unittest

from tools.retry_augmentation import classify,archive_failed,release_known_failure,retry_delay


class RetryTests(unittest.TestCase):
    def test_priority_capacity_recovery_preserves_other_backoffs(self):
        policy={'priority_models':['kimi-k3','qwen3.8-max'], 'priority_capacity_max_seconds':900}
        capacity={'reason':'Too many people are chatting with Kimi'}
        self.assertEqual(retry_delay(capacity,0,'kimi-k3',policy),300)
        self.assertEqual(retry_delay(capacity,1,'kimi-k3',policy),600)
        self.assertEqual(retry_delay(capacity,10,'kimi-k3',policy),900)
        self.assertEqual(retry_delay(capacity,10,'another-model',policy),7200)
        self.assertEqual(retry_delay({'reason':'rate limit'},10,'qwen3.8-max',policy),7200)
        self.assertEqual(retry_delay({'reason':'free points insufficient'},10,'kimi-k3',policy),86400)

    def test_priority_cannot_override_provider_wait_or_unknown_outcome(self):
        policy={'priority_models':['kimi-k3'], 'priority_capacity_max_seconds':900}
        self.assertEqual(retry_delay({'reason':'capacity','retry_after_seconds':10800},10,'kimi-k3',policy),10800)
        self.assertIsNone(retry_delay({'reason':'capacity','backend_completion_unknown':True},10,'kimi-k3',policy))
        self.assertIsNone(retry_delay({'reason':'CAPTCHA verification'},10,'kimi-k3',policy))

    def test_unknown_outcome_precedes_retryable_error_text(self):
        self.assertEqual(classify({'reason':'capacity limit', 'backend_completion_unknown':True}),('inspect_pending',None))
        self.assertEqual(classify({'reason':'capacity', 'pending_id':'model__p1'}),('inspect_pending',None))

    def test_quota_and_transient_error_have_different_delays(self):
        self.assertEqual(classify({'reason':'Poe existing free points insufficient'}),('quota_wait',86400))
        self.assertEqual(classify({'reason':'qwen_daily_model_limit'}),('quota_wait',86400))
        self.assertEqual(classify({'reason':'Model is currently at capacity'}),('capacity_backoff',300))
        self.assertEqual(classify({'reason':'error An internal error has occurred.'}),('capacity_backoff',300))
        self.assertEqual(classify({'reason':'rate limit reached'}),('rate_limit_backoff',900))
        self.assertEqual(classify({'reason':'error Permiso denegado.'}),('permission_backoff',900))
        self.assertEqual(classify({'reason':'model not supported with this account'}),('access_change_required',None))

    def test_archive_preserves_cli_evidence_and_rejects_accepted_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for d in ['requests','responses','raw/model','blocked']:(root/d).mkdir(parents=True,exist_ok=True)
            job='model__p1';at=datetime(2026,11,7,tzinfo=timezone.utc)
            record={'id':job,'model':'model','prompt_id':'p1','disposition':'accepted','backend_completion_unknown':False}
            response=root/'responses'/(job+'.json');response.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'Accepted or uncertain'):
                archive_failed(root,job,'test',at)
            record.update(disposition='rejected',backend_completion_unknown=True);response.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'Accepted or uncertain'):
                archive_failed(root,job,'test',at)
            record['backend_completion_unknown']=False;response.write_text(json.dumps(record))
            original=response.read_bytes()
            (root/'requests'/(job+'.json')).write_text('{"intent":true}')
            raw=root/'raw/model/p1.attempt1.rollout.jsonl';raw.write_bytes(b'original failed evidence\n')
            dest=archive_failed(root,job,'confirmed failure',at)
            self.assertFalse(response.exists())
            self.assertFalse(raw.exists())
            self.assertEqual((dest/'responses'/(job+'.json')).read_bytes(),original)
            self.assertEqual((dest/'raw/model/p1.attempt1.rollout.jsonl').read_bytes(),b'original failed evidence\n')
            self.assertEqual(len(json.loads((dest/'archive_manifest.json').read_text())['artifacts']),3)

    def test_pending_call_prevents_unblocking_even_if_error_is_retryable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for d in ['requests','responses','blocked']:(root/d).mkdir()
            (root/'requests/model__p1.json').write_text('{}')
            (root/'blocked/model.json').write_text('{"reason":"capacity"}')
            with self.assertRaisesRegex(ValueError,'Pending call'):
                release_known_failure(root,'model',{'reason':'capacity'},datetime.now(timezone.utc))
            self.assertTrue((root/'blocked/model.json').exists())

if __name__=='__main__':unittest.main()
