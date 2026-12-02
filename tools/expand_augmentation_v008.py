"""New six-area prompts, using the proven direct CLI collectors in a separate batch.

No v006 plans, responses, retry policy or evaluated snapshots are modified.
Each call uses explicit low effort and the existing identity/format checks.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json

import pandas as pd

from . import ROOT
from . import expand_augmentation as collector
from .augmentation_pilot import save, write_frame

OUT = ROOT / 'data/augmentation/pilot_v008_six_areas_low'
TOPICS = ROOT / 'config/augmentation_v008_topics.json'
MODELS = [m for m, route in collector.ROUTES.items()
          if route.endswith('-cli') and m != 'gpt-5.5']


def prepare():
    topics = json.loads(TOPICS.read_text())
    assert set(topics) == set(collector.DOMAINS)
    assert all(len(items) == 10 for items in topics.values())
    previous = {}
    for version in ['v006', 'v007']:
        for area, items in json.loads((ROOT / f'config/augmentation_{version}_topics.json').read_text()).items():
            previous.setdefault(area, []).extend(items)
    assert not ({item[0] for items in topics.values() for item in items}
                & {item[0] for items in previous.values() for item in items})
    prompts = []
    for repetition in range(4):
        for topic_index in range(10):
            for domain_index, domain in enumerate(collector.DOMAINS):
                subtopic, task = topics[domain][topic_index]
                words = collector.LENGTHS[(repetition + topic_index + domain_index) % 4]
                prompts.append({
                    'prompt_id': f'aug_v8_{len(prompts)+1:03d}',
                    'domain': domain, 'subtopic': subtopic, 'topic': subtopic,
                    'target_words': words, 'source_prompt_group': '',
                    'domain_justification': {
                        'philosophy': 'Conceptual or normative argument, rather than an empirical measurement.',
                        'physics': 'Explanation of a physical mechanism or physical conservation law.',
                        'mathematics': 'Mathematical reasoning, proof, geometry or probability, including abstract rotation operations.',
                        'biology': 'Explanation of a biological process or ecological/evolutionary mechanism.',
                        'computing': 'Explanation of an implemented computational mechanism or software guarantee.',
                        'creative': 'Original narrative scene in prose; its setting does not change its area.',
                    }[domain],
                    'prompt': task + f' Write one self-contained paragraph in English of approximately {words} words. '
                              'Return only the paragraph, without a title, a list, or introductory remarks.',
                })
    assert len(prompts) == len({p['prompt'] for p in prompts}) == 240
    assert Counter(p['domain'] for p in prompts) == {d: 40 for d in collector.DOMAINS}
    # Contrastamos las instrucciones nuevas con las de los dos lotes anteriores.
    old_prompts = set()
    for batch in ['pilot_v006_six_areas', 'pilot_v007_six_areas_low']:
        old_prompts.update(pd.read_csv(ROOT / 'data/augmentation' / batch / 'prompts.csv').prompt)
    assert old_prompts.isdisjoint(p['prompt'] for p in prompts)
    jobs = [{**p, 'model': m, 'training_target': m, 'route': collector.ROUTES[m],
             'id': m + '__' + p['prompt_id']} for m in MODELS for p in prompts]
    plan = {
        'schema_version': 1, 'batch_id': OUT.name, 'models': MODELS, 'jobs': jobs,
        'official_domains': collector.DOMAINS, 'requested_reasoning_effort': 'low',
        'requested_lengths': collector.LENGTHS, 'prompts_per_model': 240,
        'subtopics_per_area': 10, 'prompts_per_area_and_model': 40, 'proxy_mapping': {},
        'topics_sha256': hashlib.sha256(TOPICS.read_bytes()).hexdigest(),
        'official_sources': ['https://www.kaggle.com/competitions/name-that-llm/overview/abstract',
                             'https://www.kaggle.com/competitions/name-that-llm/data'],
        'sources_read_utc_date': '2026-11-09',
        'source_method': 'Read rendered official overview and dataset description through existing browser.',
        'authorization': 'User on 2026-11-16: y de claude y gpt? No hace flata ya la distribución uniforme, haz lo que puedas',
        'prompt_origin': 'New project-authored tasks on 60 new subtopics; no official response or held-out prompt used.',
        'coverage_policy': 'User waived uniform class coverage; available models proceed independently. Area quotas are a design choice. '
                           'Nine available direct CLI models only; this is not balanced coverage of all 18 classes.',
        'identity_policy': 'Exact model identifiers; Claude metadata checked; Codex configured-model evidence remains experimental. No surrogates.',
        'access_policy': 'Existing authenticated CLI accounts only, no purchases or new metered API setup.',
        'reasoning_policy': 'Explicit low for every call. Codex effort checked against rollout; Claude effective budget not exposed.',
        'retry_policy': 'One attempt per cell; stop the affected model on unknown outcome, access, identity or quota failure. No automatic replay.',
        'historical_batches': 'Separate from all v004/v005/v006/v007 responses and evaluated copies.',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ['requests', 'responses', 'raw', 'blocked', 'workdir', 'attempt_history']:
        (OUT / name).mkdir(exist_ok=True)
    path = OUT / 'plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan, 'Existing plan changed; use a new version.'
    else:
        save(path, plan)
    write_frame(OUT / 'prompts.csv', pd.DataFrame(prompts))
    (OUT / 'system_prompt.md').write_text(collector.claude.SYSTEM_PROMPT + '\n')
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run-cli', 'status'])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--max-per-model', type=int, default=240)
    args = parser.parse_args()
    collector.OUT = OUT
    if args.action in ['prepare', 'run-cli']:
        prepare()
    if args.action == 'run-cli':
        with (OUT / '.cli.runner.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            collector._run_cli(args.workers, args.max_per_model, MODELS)
    else:
        result = collector.export()
        print(json.dumps({k: result[k] for k in ['batch_id', 'planned', 'accepted_rows', 'outcomes', 'pending_requests']}, indent=2))


if __name__ == '__main__':
    main()
