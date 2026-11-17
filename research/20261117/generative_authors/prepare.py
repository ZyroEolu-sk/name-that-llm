from pathlib import Path
import importlib.util,json,hashlib,shutil
ROOT=Path(__file__).resolve().parents[3];SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/generative_authors_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert not OUT.exists(),'Existing campaign: inspect before changing frozen inputs'
 spec=importlib.util.spec_from_file_location('author_definitions',SOURCE/'core.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 old=ROOT/'outputs/augmentation_effect_v1';f=json.loads((old/'frozen.json').read_text());assert sha(old/'original.csv')==f['files_sha256']['original.csv']
 base=json.loads((ROOT/'outputs/llm_boosting_v1/protocol.json').read_text())['models']['qwen3_8b']
 OUT.mkdir(parents=True);shutil.copy2(old/'original.csv',OUT/'original.csv')
 protocol=dict(spec=m.SPEC,labels=f['labels'],partitions=f['partitions'],base=base,input_hashes={'outputs/generative_authors_v1/original.csv':sha(OUT/'original.csv'),'outputs/augmentation_effect_v1/frozen.json':sha(old/'frozen.json')},authorization='User requested18 generative author specialists, explicitly including GLM',training='Original FIT1727 only; own-author rows per adapter; no synthetic rows; raw text next-token prediction',selection='Minimum mean per-text development NLL among3 epochs separately for each author; seal all18 choices before holdout',classification='Argmax mean next-token log probability, equal author priors; same text tokenization and span across18 adapters; no biases fitted on holdout',scope='Three-epoch single-seed pilot; not convergence; historical prompt-group dev/holdout',max_parameters_in_gpu='One base and one adapter at a time; never18 base models',stronger_model_option='Full14B NF4 checked at9.94GB stored weights; CPU offload or larger GPU required; not automatically substituted')
 m.save(OUT/'protocol.json',protocol);print(json.dumps({'authors':len(f['labels']),'base':base['repo'],'epochs_per_author':3,'original_fit':1727,'development':432,'holdout':540}))
if __name__=='__main__':main()
