"""Read public Kaggle discussions and retain source links for a data audit."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from html import unescape
import json
import re

from kaggle.api.kaggle_api_extended import KaggleApi

from . import ROOT

OUT = ROOT / 'reports/external_data_20261107'
TOPICS = [749629, 749455, 750224, 750267, 751871, 752280,
          752539, 752766, 753779, 753974, 755371, 756294]


def client():
    api = KaggleApi()
    api.authenticate()
    return api


def read_topic(identifier):
    topic, comments, _ = client().forums_topic_show(identifier)
    content = topic.content or ''
    links = sorted(set(unescape(s) for s in re.findall(r'href=["\x27]([^"\x27]+)', content)))
    record = {'id': identifier, 'title': topic.title, 'author': topic.author_name,
              'post_date': str(topic.post_date), 'url': f'https://www.kaggle.com/competitions/name-that-llm/discussion/{identifier}',
              'links': links, 'content_sha256': hashlib.sha256(content.encode()).hexdigest(),
              'content_html': content,
              'comments': [{'author': c.author_name, 'date': str(c.post_date), 'content_html': c.content}
                           for c in comments]}
    (OUT / 'topics' / f'{identifier}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    return {k: v for k, v in record.items() if k not in ['content_html', 'comments']}


def main():
    (OUT / 'topics').mkdir(parents=True, exist_ok=True)
    api = client()
    topics = {}
    for page in range(1, 11):
        result = api.competition_list_topics('name-that-llm', sort_by='new', page=page)
        if not result.topics:
            break
        for t in result.topics:
            topics[t.id] = {'id': t.id, 'title': t.title, 'date': str(t.post_date), 'votes': t.votes}
        if len(result.topics) < 20:
            break
    (OUT / 'topic_index.json').write_text(json.dumps(list(topics.values()), ensure_ascii=False, indent=2) + '\n')
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(read_topic, TOPICS))
    (OUT / 'discussion_sources.json').write_text(json.dumps({
        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
        'topics_indexed': len(topics), 'read_topics': results}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'topics_indexed': len(topics), 'read_topics': results}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
