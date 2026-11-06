"""Prepare small offline wheels for the fixed private attribution ensemble.

This helper downloads Python packages only. It does not download model weights,
train a model, classify competition data, or submit to any competition.
"""

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from packaging.version import Version


os.environ.update({'USE_TF': '0', 'USE_FLAX': '0', 'TOKENIZERS_PARALLELISM': 'false',
                   'HF_HUB_DISABLE_TELEMETRY': '1'})
STARTED = time.time()
WHEELHOUSE = Path('/kaggle/working/offline_wheels')
WHEELHOUSE.mkdir(parents=True, exist_ok=True)
REQUIREMENTS = [
    'transformers==4.57.6',
    'huggingface-hub==0.36.2',
    'tokenizers==0.22.2',
    'scikit-learn==1.6.1',
    'joblib==1.6.0',
    'librosa==0.11.0',
]
original = {name: metadata.version(name) for name in ('torch', 'numpy')}
print('Original core versions:', original, flush=True)
(WHEELHOUSE / 'requirements.txt').write_text('\n'.join(REQUIREMENTS) + '\n', encoding='utf-8')
subprocess.run([sys.executable, '-m', 'pip', 'download', '--disable-pip-version-check',
                '--only-binary=:all:', '--no-deps', '--dest', str(WHEELHOUSE),
                *REQUIREMENTS], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '--no-index', '--find-links', str(WHEELHOUSE), '--no-deps',
                *REQUIREMENTS], check=True)

try:
    torchao_version = metadata.version('torchao')
except metadata.PackageNotFoundError:
    torchao_version = None
torchao_removed = torchao_version is not None and Version(torchao_version) < Version('0.16.0')
if torchao_removed:
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '--yes', 'torchao'], check=True)

assert {name: metadata.version(name) for name in original} == original

# Verify the actual architectures as well as the lazy Auto classes. No weights
# are loaded, and the inference environment will run this same offline setup.
import torch
import numpy
import pandas
import pyarrow
import sklearn
import scipy
import joblib
import tokenizers
from transformers import (AutoModel, AutoModelForSequenceClassification,
                          ModernBertForSequenceClassification,
                          RobertaForSequenceClassification, RobertaModel)

packages = ['torch', 'numpy', 'transformers', 'huggingface-hub', 'tokenizers',
            'scikit-learn', 'joblib', 'librosa', 'pandas', 'pyarrow', 'scipy',
            'safetensors', 'threadpoolctl']
manifest = {
    'status': 'completed', 'python': sys.version,
    'requirements': REQUIREMENTS, 'core_versions_unchanged': original,
    'packages': {name: metadata.version(name) for name in packages},
    'torchao_removed': torchao_removed, 'torchao_previous_version': torchao_version,
    'imports_verified': ['AutoModel', 'AutoModelForSequenceClassification',
                         'ModernBertForSequenceClassification',
                         'RobertaForSequenceClassification', 'RobertaModel',
                         'sklearn', 'pandas', 'pyarrow'],
    'wheels': {path.name: {'bytes': path.stat().st_size,
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
               for path in sorted(WHEELHOUSE.glob('*.whl'))},
    'seconds': time.time() - STARTED,
    'model_weights_downloaded': False, 'competition_submission_performed': False,
}
assert len(manifest['wheels']) == len(REQUIREMENTS)
assert not any(name.lower().startswith(('torch-', 'numpy-')) for name in manifest['wheels'])
Path('/kaggle/working/runtime_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('OFFLINE_RUNTIME_READY', json.dumps(manifest), flush=True)
