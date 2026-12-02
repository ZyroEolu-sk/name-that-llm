"""Freeze a three-epoch experiment from uncleaned source snapshots.
Only source/view selection, permissions and evaluation isolation are applied.
No refusal, length, quality, label-conflict or duplicate-text cleaning is applied.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,re,shutil,math,gc
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/qwen_all_sources_v1'
REPORT=ROOT/'reports/experimentos/qwen_all_sources_v1'
SOURCE=Path(__file__).parent
INVENTORY=ROOT/'reports/limpieza/auditoria_completa_v003/fuentes.csv'
BASE=ROOT/'outputs/augmentation_v004/base_qwen3_14b_nf4_27layers'
CONTROL=ROOT/'outputs/screening_qwen_combo_v1/many8_mean'
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def normal(s):return s.fillna('').str.normalize('NFKC').str.casefold().str.replace(r'\s+',' ',regex=True).str.strip()
def policy(r):
 p=Path(r.archivo);name=p.name;cat=r.categoria
 if cat=='Original':return False,'Official FIT loaded separately; DEV/holdout remain evaluation only.'
 if cat=='Externo':
  if any(x in r.archivo for x in ['enaimaan__','olegzholobov__']):return False,'Unresolved response permissions / mixed source rights; no blanket approval.'
  if 'snapshot_20261107' in r.archivo and any(x in r.archivo for x in ['crtproduction__','prvsiyan__']):return False,'Older snapshot of a source with a newer canonical version.'
  if name in ['teacher_input.csv','teacher_input_pairs.csv','tells_v4_filtered.parquet','tells_v4_pass.parquet','balanced_20k_articles.parquet','ntl_encoder_pool_122k.parquet','provenance.jsonl']:return False,'Subset or alternate representation of a selected source.'
  if name=='balanced_20k_sentences.parquet':return False,'User excluded sentence fragments from training.'
  return True,'Uncleaned external table; declared labels and quality flags retained.'
 if cat=='Generado':
  if name=='balanced_50_available.csv' or name in ['responses.jsonl','verified.jsonl','train_extra_astra_experimental.csv']:return False,'Alternate export/subset of the selected canonical batch table.'
  if float(r.filas_archivo)==0:return False,'Empty source; represented in inventory.'
  return True,'Uncleaned generated batch; experimental identity remains declared, not verified.'
 if cat=='Derivado' and any(x in r.archivo for x in ['sentence_perturbations_v001/','word_perturbations_v001/','/synthetic_splices.parquet']):return True,'Existing transformation included under all-data request; ancestry retained.'
 return False,'Historical copy, publication copy, diagnostic feature view or review pool; not an additional source.'
def read(r,labels):
 p=ROOT/r.ruta_lectura
 if r.formato=='parquet':d=pd.read_parquet(p)
 elif r.formato=='csv':d=pd.read_csv(p,dtype=str,keep_default_na=False)
 else:d=pd.read_json(p,lines=True,dtype=False)
 d['source_row']=np.arange(1,len(d)+1)
 if r.formato_ancho:d=d.melt(id_vars=['id','source_row','prompt'],value_vars=labels,var_name='model',value_name='text').dropna(subset=['text'])
 else:d=d.rename(columns={r.columna_texto:'text',r.columna_modelo:'model'})
 d['source_file']=r.archivo;d['source_dataset_inventory']=r.dataset;d['source_category']=r.categoria
 d['declared_license']=r.licencia_declarada
 if 'kilupy__' in r.archivo:d['declared_license']='CC BY 4.0 (source README)'
 return d

def main():
 if (OUT/'frozen.json').exists():raise RuntimeError('Already frozen; inspect before rerunning preparation.')
 OUT.mkdir(exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
 save(OUT/'preparation_state.json',dict(phase='loading_uncleaned_sources'))
 inv=pd.read_csv(INVENTORY,keep_default_na=False)
 parent=json.loads((CONTROL.parent/'protocol.json').read_text())
 original=pd.read_csv(ROOT/'data/original/train.csv',dtype=str,keep_default_na=False)
 assert sha(ROOT/'data/original/train.csv')==parent['data_sha256']
 labels=parent['labels'];parts=parent['partitions'];reserved_ids=set(parts['dev']+parts['holdout'])
 reserved_groups=set(original.loc[original.id.isin(reserved_ids),'prompt_id'])
 reserved_text=set(normal(original.loc[original.id.isin(reserved_ids),'text']))
 test=pd.read_csv(ROOT/'data/original/test.csv',dtype=str,keep_default_na=False)
 reserved_text.update(normal(test.text))
 permissions_text=set();permissions_sources=['enaimaan/ntl-openai-generated-responses','olegzholobov/name-that-llm-response-corpus']
 for r in inv.itertuples():
  if r.categoria=='Externo' and any(x in r.archivo for x in ['enaimaan__','olegzholobov__']):permissions_text.update(normal(read(r,labels).text))
 permissions_text.discard('')
 decisions=[];tables=[];excluded=[];inputs=[]
 for r in inv.itertuples():
  selected,reason=policy(r);decisions.append(dict(archivo=r.archivo,selected=selected,reason=reason,source_rows=int(float(r.filas_archivo))))
  if not selected:continue
  d=read(r,labels);d=d.astype('string').fillna('')
  text=normal(d.text)
  excluded_reason=pd.Series('',index=d.index)
  bad=text.isin(reserved_text)
  for col in ['id','source_id','source_id_a','source_id_b','article_id']:
   if col in d:bad|=d[col].isin(reserved_ids)
  for col in ['source_prompt_group','source_prompt_group_a','source_prompt_group_b','source_prompt_id']:
   if col in d:bad|=d[col].isin(reserved_groups)
  excluded_reason.loc[bad]='known_reserved_lineage_or_text'
  rights=text.isin(permissions_text)
  for col in ['source','source_dataset']:
   if col in d:rights|=d[col].isin(permissions_sources)
  if 'source_license' in d:
   rights|=d.source_license.str.contains(r'(?i)non.?commercial|CC.?BY.?NC|no.?training|all rights reserved',regex=True)
  excluded_reason.loc[rights]+='; unresolved_or_restricted_permissions'
  if bad.any() or rights.any():
   e=d.loc[bad|rights,[c for c in ['source_file','source_row','id','model'] if c in d]].copy();e['reason']=excluded_reason.loc[e.index];excluded.append(e)
  d=d.loc[~(bad|rights)].copy()
  assert d.model.isin(labels).all(),r.archivo
  if 'id' not in d:d['id']=''
  d['source_record_id']=d.id
  # Missing response strings remain empty; they are not silently discarded.
  d['text_was_missing']=d.text.eq('')
  tables.append(d)
  inputs.append(dict(file=r.ruta_lectura,sha256=sha(ROOT/r.ruta_lectura),rows_loaded=int(float(r.filas_archivo)),rows_eligible=len(d)))
 pool=pd.concat(tables,ignore_index=True).fillna('');del tables;gc.collect()
 pool['id']=['external_'+str(i).zfill(7) for i in range(len(pool))]
 # Fixed evaluation isolation rule inherited from prior augmentation protocols.
 # This is not content cleaning: no refusals, quality flags or duplicates are removed.
 save(OUT/'preparation_state.json',dict(phase='checking_reserved_lexical_overlap',rows=len(pool)))
 vec=TfidfVectorizer(analyzer='char',ngram_range=(5,5),dtype=np.float32)
 official=original.text.tolist()+test.text.tolist();matrix=vec.fit_transform(official)
 indices=np.r_[np.flatnonzero(original.id.isin(reserved_ids)),np.arange(len(original),len(official))]
 protected=matrix[indices]
 near=np.zeros(len(pool),dtype=bool);scores=np.zeros(len(pool),dtype=np.float32)
 for start in range(0,len(pool),512):
  values=(vec.transform(pool.text.iloc[start:start+512])@protected.T).toarray()
  scores[start:start+len(values)]=values.max(axis=1);near[start:start+len(values)]=scores[start:start+len(values)]>=.95
  if start%25600==0:save(OUT/'preparation_state.json',dict(phase='checking_reserved_lexical_overlap',checked=start,total=len(pool)))
 if near.any():
  e=pool.loc[near,['source_file','source_row','source_record_id','model']].copy();e['reason']='reserved_char5_cosine_ge_0.95';e['score']=scores[near];excluded.append(e)
 pool=pool.loc[~near].reset_index(drop=True)
 pool.to_parquet(OUT/'additional_sources.parquet',index=False)
 original.to_csv(OUT/'original.csv',index=False)
 pd.DataFrame(decisions).to_csv(REPORT/'source_selection.csv',index=False)
 pd.concat(excluded,ignore_index=True).to_parquet(OUT/'evaluation_and_permissions_exclusions.parquet',index=False)
 # Original identities, development and holdout ordering remain unchanged.
 frame=pd.concat([original,pool[['id','text','model']]],ignore_index=True)
 lookup={v:i for i,v in enumerate(frame.id)}
 splits={k:np.array([lookup[v] for v in ids],dtype=np.int64) for k,ids in parts.items()}
 fit=np.r_[splits['fit'],np.arange(len(original),len(frame))]
 assert frame.id.is_unique and not set(fit)&set(np.r_[splits['dev'],splits['holdout']])
 steps_per_epoch=math.ceil(len(fit)/16);steps=3*steps_per_epoch
 # Epoch permutations visit every admissible row. Pad only the last batch of each epoch.
 schedules=[]
 for epoch in range(3):
  order=np.random.default_rng(44+epoch).permutation(fit)
  if len(order)%16:order=np.r_[order,order[:16-len(order)%16]]
  schedules.append(order.reshape(-1,16))
 schedule=np.concatenate(schedules)
 np.save(OUT/'schedule.npy',schedule)
 for epoch in range(3):assert set(schedule[epoch*steps_per_epoch:(epoch+1)*steps_per_epoch].ravel())==set(fit)
 assert not np.isin(schedule,np.r_[splits['dev'],splits['holdout']]).any()
 save(OUT/'preparation_state.json',dict(phase='tokenizing_to_disk',rows=len(frame),steps=steps))
 tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
 offsets=[0];empty=0;short=0
 with (OUT/'tokens.bin').open('wb') as target:
  for start in range(0,len(frame),512):
   batch=tokenizer(frame.text.iloc[start:start+512].fillna('').tolist(),add_special_tokens=False,truncation=True,max_length=384)['input_ids']
   for row in batch:
    short+=len(row)<8
    if not row:row=[tokenizer.eos_token_id];empty+=1
    np.asarray(row,dtype=np.int32).tofile(target);offsets.append(offsets[-1]+len(row))
   if start%25600==0:save(OUT/'preparation_state.json',dict(phase='tokenizing_to_disk',checked=start,total=len(frame)))
 np.save(OUT/'token_offsets.npy',np.asarray(offsets,dtype=np.int64))
 assert len(offsets)==len(frame)+1
 for name in ['protocol.json','encoder/complete.json','encoder/development.npz','holdout_predictions.npz','final_audit.json']:
  target=OUT/'control'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(CONTROL/name,target)
 control_audit=json.loads((CONTROL/'final_audit.json').read_text());assert control_audit['passed']
 counts=pool.groupby(['source_file','model']).size().rename('rows').reset_index();counts.to_csv(REPORT/'training_coverage.csv',index=False)
 frozen=dict(utc=datetime.now(timezone.utc).isoformat(),labels=labels,partitions=parts,original_fit_rows=len(parts['fit']),additional_rows=len(pool),training_rows=len(fit),epochs=3,steps_per_epoch=steps_per_epoch,steps=steps,batch=16,seed=44,
  padded_rows_per_epoch=steps_per_epoch*16-len(fit),inputs=inputs,empty_responses_retained=empty,short_responses_retained=short,
  policy='No content cleaning, text normalization or deduplication of training records. Canonical source/view selection, permissions and evaluation isolation only. Text remains byte-equivalent to parsed source string.',
  model='Qwen3-14B base, local 27-block NF4 backbone; QLoRA rank16; normalized means of layers 2,4,6,8,12,16,20,24 -> linear18',
  labels_note='Public and experimental labels are declared, not newly authenticated. Conflicts and uncertain identities retained under uncleaned all-data scope.',
  selection='DEV BA then cross entropy; every 1000 steps and epoch end; exactly three complete epochs; no plateau termination.',
  reference='Historical original-only 300-step control. Different data AND budget: not a matched causal data-only ablation.',
  control_dir=str(CONTROL.relative_to(ROOT)),control_checkpoint_sha256=sha(CONTROL/'encoder/selected.pt'),
  base_provenance=json.loads((ROOT/'outputs/augmentation_v004/base_provenance.json').read_text()),
  restrictions=['No reserved IDs, known ancestors, exact normalized reserved/test text, char5 cosine>=.95 to reserved/test.', 'Historical split reused; unknown semantic ancestry may remain.', 'Snapshots fixed; live generated rows after capture are not included.', 'No automatic extension, Kaggle submission or publication.'],
  files_sha256={str(p.relative_to(OUT)):sha(p) for p in [OUT/'additional_sources.parquet',OUT/'original.csv',OUT/'schedule.npy',OUT/'tokens.bin',OUT/'token_offsets.npy',OUT/'evaluation_and_permissions_exclusions.parquet']})
 save(OUT/'frozen.json',frozen)
 save(REPORT/'plan.json',frozen)
 save(OUT/'preparation_state.json',dict(phase='complete',training_rows=len(fit),steps=steps,epochs=3))
 print(json.dumps({k:frozen[k] for k in ['training_rows','additional_rows','epochs','steps','empty_responses_retained','short_responses_retained']}),flush=True)
if __name__=='__main__':main()
