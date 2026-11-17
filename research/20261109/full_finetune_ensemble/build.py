"""Package reviewed local sources for private Kaggle execution."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    library=ROOT/'research/20261108/style_adapter_memory/implementation.py'
    sources={'full_core.py':(SRC/'core.py').read_text(),'linguistic_library.py':library.read_text(),
             'train_runner.py':(SRC/'train_runner.py').read_text()}
    bootstrap='''import os
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
import subprocess,sys
from pathlib import Path
subprocess.run([sys.executable,'-m','pip','install','--no-deps','transformers==4.57.6','tokenizers==0.22.2','huggingface-hub==0.36.2','nltk==3.9.2','scikit-learn==1.6.1','joblib==1.5.3'],check=True)
code=Path('/kaggle/working/full_ensemble_code');code.mkdir(exist_ok=True)
'''
    bootstrap+='SOURCES='+repr(sources)+'\n'
    bootstrap+="for name,source in SOURCES.items():(code/name).write_text(source)\nsubprocess.run([sys.executable,'-u',str(code/'train_runner.py')],check=True)\n"
    train=ROOT/'notebooks/kaggle/full_finetune_ensemble_train'
    infer=ROOT/'notebooks/kaggle/full_finetune_ensemble_inference'
    (train/'train.py').write_text(bootstrap)
    (infer/'inference.py').write_text((SRC/'inference_runner.py').read_text())
    common=dict(language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,
                competition_sources=['name-that-llm'],dataset_sources=[],model_sources=[],machine_shape='NvidiaTeslaT4')
    train_id='shengkaizhu/ntl-full-finetune-style-ensemble-training-v1'
    infer_id='shengkaizhu/ntl-full-finetune-style-ensemble-inference-v1'
    for folder,values in [(train,dict(id=train_id,title='NTL Full Finetune Style Ensemble Training v1',code_file='train.py',enable_internet=True,kernel_sources=[])),
                          (infer,dict(id=infer_id,title='NTL Full Finetune Style Ensemble Inference v1',code_file='inference.py',enable_internet=False,kernel_sources=[train_id]))]:
        (folder/'kernel-metadata.json').write_text(json.dumps(common|values,indent=2)+'\n')
    protocol=dict(status='prepared',authorization='User explicitly requested new training without frozen weights, weighted ensemble and competition submission.',
                  assumption='ModernBERT-base fully trainable; optional model clarification pending. Full Qwen14B weights cannot fit the current free T4 training recipe.',
                  train_kernel=train_id,inference_kernel=infer_id,
                  inputs='Official competition train only. No new private augmentation upload.',
                  members=['fully trainable ModernBERT-base classifier','fully trainable ModernBERT-base with numeric/POS style branch and learned slots','word/character TF-IDF LinearSVC'],
                  selection='Predeclared 0.25 simplex weight grid with at least two nonzero members; inner grouped dev only. Epoch selection max 5, seed 42. Separate 20% outer prompt holdout.',
                  evaluation='BA per member, weighted score ensemble BA, paired prompt bootstrap delta versus plain. One seed; not proof of improvement over historical best ensemble.',
                  no_freeze='Every parameter requires_grad; audit every gradient, parameter changes in embedding, middle and late backbone matrices; full AdamW.',
                  source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [SRC/'core.py',SRC/'train_runner.py',SRC/'inference_runner.py',library]},
                  training_script_sha256=sha(train/'train.py'))
    (ROOT/'reports/full_finetune_ensemble_protocol_20261109.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(protocol,indent=2))

if __name__=='__main__':main()
