"""Freeze a paired GLM exclusion experiment from the completed augmentation snapshot."""
from pathlib import Path
from datetime import datetime,timezone
import copy,csv,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[3]
PARENT=ROOT/'outputs/augmentation_effect_v1'
OUT=ROOT/'outputs/augmentation_no_glm_v1'
EXCLUDED={'glm-5.3','glm-5.3-flash'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def main():
 assert not OUT.exists(),'New campaign only; review existing artifacts before rerunning'
 frozen=json.loads((PARENT/'frozen.json').read_text())
 for name,h in frozen['files_sha256'].items():assert sha(PARENT/name)==h,name
 audit=json.loads((PARENT/'independent_audit.json').read_text());assert audit['passed']
 assert sha(PARENT/'results.json')==audit['results_sha256']
 with (PARENT/'original.csv').open() as f:original=list(csv.DictReader(f))
 with (PARENT/'augmentation.csv').open() as f:
  reader=csv.DictReader(f);fields=reader.fieldnames;aug=list(reader)
 kept=[r for r in aug if r['model'] not in EXCLUDED];removed=[r for r in aug if r['model'] in EXCLUDED]
 fit=set(frozen['partitions']['fit']);omitted=[r['id'] for r in original if r['id'] in fit and r['model'] in EXCLUDED]
 assert len(omitted)==192 and len(removed)==12 and len(kept)==7310
 OUT.mkdir(parents=True);shutil.copy2(PARENT/'original.csv',OUT/'original.csv')
 with (OUT/'augmentation.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(kept)
 shutil.copytree(PARENT/'control',OUT/'control')
 kept_ids={r['id'] for r in kept}
 with (OUT/'provenance.jsonl').open('w') as stream:
  for line in (PARENT/'provenance.jsonl').read_text().splitlines():
   if json.loads(line)['id'] in kept_ids:stream.write(line+'\n')
 shutil.copy2(PARENT/'prompts.csv',OUT/'prompts.csv')
 for variant in ['natural','balanced']:
  dest=OUT/'matched_controls'/variant;dest.mkdir(parents=True)
  for name in ['holdout_predictions.npz','encoder/development.npz','encoder/complete.json','selection_audit.json','protocol.json']:
   target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(PARENT/variant/name,target)
 save(OUT/'excluded.json',dict(labels=sorted(EXCLUDED),original_fit_ids=omitted,synthetic_ids=[r['id'] for r in removed],scope='Training only; all development and holdout labels retained'))
 new=copy.deepcopy(frozen);new.update(utc=datetime.now(timezone.utc).isoformat(),augmentation_rows=len(kept),excluded_training_labels=sorted(EXCLUDED),excluded_original_fit_ids=omitted,original_fit_rows_after_exclusion=1535,original_weight_rows=1727,parent_frozen_sha256=sha(PARENT/'frozen.json'),parent_audit_sha256=sha(PARENT/'independent_audit.json'),parent_snapshot='outputs/augmentation_effect_v1',parent_augmentation_rows=len(aug),removed_synthetic_rows=len(removed),excluded_rows=len(removed))
 from collections import Counter
 new['rows_by_model']=dict(Counter(r['model'] for r in kept));new['rows_by_source']=dict(Counter(r['source_batch'] for r in kept));new['rows_by_identity']=dict(Counter(r['label_status'] for r in kept))
 new['policy'].update(exclusion='All GLM-5.3 and GLM-5.3-Flash training examples, original and synthetic',evaluation='All 18 labels on unchanged dev432 and holdout540, including GLM60',primary_comparison='Each no-GLM arm versus its matching historical arm with GLM',balanced='Uniform synthetic authors among remaining 14; no positive GLM training targets',loss='Unchanged original full-fit class weights with numerator1727; retain18 output logits')
 new['limitations']+=['GLM classes receive no positive training targets; output classes are retained, not masked.', 'Removing rows changes sampling exposure; matched optimizer steps and batch sizes, not identical examples or token counts.', 'Same historical development and holdout used for previous experiments: exploratory ablation.']
 new['files_sha256']={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}
 save(OUT/'frozen.json',new)
 print(json.dumps(dict(original_fit=1535,synthetic_fit=len(kept),excluded_original=len(omitted),excluded_synthetic=len(removed),development=432,holdout=540,output_classes=18)))
if __name__=='__main__':main()
