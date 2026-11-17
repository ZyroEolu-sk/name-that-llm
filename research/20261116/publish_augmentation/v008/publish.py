"""Separate additive v008 release; independent checkout from the ongoing v006/v007 publisher."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('ntl_publisher_v008', Path(__file__).resolve().parents[1] / 'publish.py')
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)
publisher.STATE = publisher.ROOT / 'outputs/shared/augmentation_v008_publisher'
publisher.CLONE = publisher.ROOT / 'outputs/shared/publish_v008_checkout'
publisher.RELATIVE = Path('data/augmentation/releases/v008')
publisher.TEMPLATES = Path(__file__).parent / 'templates'
publisher.SOURCES = ['pilot_v008_six_areas_low']
publisher.PROMPT_SOURCES = list(publisher.SOURCES)
publisher.PROMPT_COUNT = 240
publisher.RELEASE_ID = 'v008'
publisher.PLANNED_CELLS = dict(planned_unique_cells=2160,v008_planned_unique_cells=2160)
publisher.EXTRA_FORBIDDEN = [publisher.CLONE / 'data/augmentation/releases/v006_v007/samples.csv']

if __name__ == '__main__':
    publisher.main()
