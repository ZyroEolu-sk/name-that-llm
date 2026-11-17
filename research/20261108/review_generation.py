"""One-time review; preserve uncertain calls and never replay comparisons."""
from pathlib import Path
import hashlib
import json
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
COL=ROOT/'data/augmentation/pilot_v006_six_areas'

def review_qwen_comparison():
    path=COL/'blocked/qwen3.8-max.json'
    if not path.exists():return {'action':'no_qwen_block'}
    block=json.loads(path.read_text())
    assert block.get('reason')=='ambiguous_multiple_response_candidates'
    assert block.get('backend_completion_unknown') is False
    response=COL/'responses'/(block['failed_id']+'.json')
    record=json.loads(response.read_text())
    assert record['disposition']=='rejected' and record.get('backend_completion_unknown') is False
    assert len(record.get('raw_candidates',[]))>=2
    # Keep intent, candidates and rejection exactly where they were. Only the
    # route stop is reviewed: this completed pair stays excluded, unreplayed.
    protected={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
               [response,COL/'requests'/(block['failed_id']+'.json'),COL/'raw'/(block['failed_id']+'.json')] if p.exists()}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target=COL/'attempt_history'/block['failed_id']/('review_skip_'+stamp)
    target.mkdir(parents=True)
    path.rename(target/'blocked.json')
    decision={'reviewed_utc':datetime.now(timezone.utc).isoformat(),'model':'qwen3.8-max',
              'id':block['failed_id'],'decision':'Keep completed ambiguous comparison rejected. Continue only other, never-submitted planned prompts.',
              'replay_authorized':False,'protected_artifacts_sha256':protected}
    (target/'inspection.json').write_text(json.dumps(decision,indent=2)+'\n')
    for name,wanted in protected.items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==wanted
    return decision

if __name__=='__main__':
    result=review_qwen_comparison()
    (ROOT/'reports/augmentation_v006_comparison_review_20261108.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
