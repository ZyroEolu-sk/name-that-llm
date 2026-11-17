"""Separate additive v009 release; independent checkout from the ongoing v006/v007 publisher."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('ntl_publisher_v009', Path(__file__).resolve().parents[1] / 'publish.py')
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)
publisher.STATE = publisher.ROOT / 'outputs/shared/augmentation_v009_publisher'
publisher.CLONE = publisher.ROOT / 'outputs/shared/publish_v009_checkout'
publisher.RELATIVE = Path('data/augmentation/releases/v009')
publisher.TEMPLATES = Path(__file__).parent / 'templates'
publisher.SOURCES = ['pilot_v009_reconstructed_fit_low']
publisher.PROMPT_SOURCES = list(publisher.SOURCES)
publisher.PROMPT_COUNT = 1152
publisher.RELEASE_ID = 'v009'
publisher.PLANNED_CELLS = dict(planned_unique_cells=10368,v009_planned_unique_cells=10368)
publisher.EXTRA_FORBIDDEN = [publisher.CLONE / 'data/augmentation/releases/v006_v007/samples.csv', publisher.CLONE / 'data/augmentation/releases/v008/samples.csv']

import json
plan = json.loads((publisher.ROOT / 'data/augmentation/pilot_v009_reconstructed_fit_low/plan.json').read_text())
publisher.PROMPT_FIELDS = publisher.PROMPT_FIELDS + ['source_domain','source_task_type','inferred_prompt','reconstruction_confidence','confidence_is_self_rated','reconstruction_author','reconstruction_source','reconstruction_license','reconstruction_source_sha256','wave']
publisher.PLANNED_CELLS.update(source_fit_groups=plan['source_fit_groups'],excluded_dev_groups=plan['excluded_dev_groups'],excluded_holdout_groups=plan['excluded_holdout_groups'],prompt_source=plan['source_url'],prompt_source_license=plan['source_license'],prompt_source_sha256=plan['source_sha256'],discussion_url=plan['discussion_url'],source_prompts_are_reconstructions=True,global_reconstruction_protocol_used=False)

if __name__ == '__main__':
    publisher.main()
