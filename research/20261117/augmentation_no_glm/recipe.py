# Separate augmentation experiment. Definitions above are copied from the audited control.
CAMPAIGN=ROOT/'outputs/augmentation_no_glm_v1'
EXPERIMENT_SOURCE=ROOT/'research/20261117/augmentation_no_glm'
FOLLOWUP=CAMPAIGN
CURRENT_ARM='many8_mean'
TRAINING_VARIANT=None
CONTROL=ROOT/'outputs/screening_qwen_combo_v1/many8_mean'
CONTROL_SAMPLER=sampler_indices
CONTROL_LORA_SPEC=copy.deepcopy(LORA_SPEC)
LORA_SPEC=dict(LORA_SPEC,training_ids='1535 non-GLM original fit IDs plus7310 frozen non-GLM synthetic IDs; all18 output classes retained')
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix


def immutable_json(path,value):
    if path.exists():assert json.loads(path.read_text())==value, f'Frozen artifact changed: {path}'
    else:save_json(path,value)


def augmentation_context():
    frozen=json.loads((CAMPAIGN/'frozen.json').read_text())
    for name,h in frozen['files_sha256'].items():assert digest(CAMPAIGN/name)==h,name
    assert digest(ROOT/'research/20261115/screening/qwen_combo.py')==frozen['control_source_sha256']
    assert digest(CONTROL/'encoder/selected.pt')==frozen['control_checkpoint_sha256']
    assert CONTROL_LORA_SPEC==frozen['control_lora'], 'Control policy changed'
    assert {k:v for k,v in LORA_SPEC.items() if k!='training_ids'}=={k:v for k,v in CONTROL_LORA_SPEC.items() if k!='training_ids'}
    for record in frozen['base_provenance']['files']:
        assert digest(BASE_PATH/record['local_shard'])==record['sha256']
    for name,h in json.loads((EXPERIMENT_SOURCE/'build_manifest.json').read_text())['files_sha256'].items():
        assert digest(ROOT/name)==h,name
    original=pd.read_csv(CAMPAIGN/'original.csv',dtype=str,keep_default_na=False)
    aug=pd.read_csv(CAMPAIGN/'augmentation.csv',dtype=str,keep_default_na=False)
    frame=pd.concat([original,aug],ignore_index=True).fillna('')
    labels=frozen['labels'];lookup={v:i for i,v in enumerate(original.id)}
    splits={k:np.array([lookup[v] for v in ids],dtype=np.int64) for k,ids in frozen['partitions'].items()}
    full_original_fit=splits['fit'].copy()
    excluded_labels=set(frozen['excluded_training_labels'])
    original_fit=np.array([i for i in full_original_fit if frame.model.iloc[i] not in excluded_labels],dtype=np.int64)
    excluded_fit=np.setdiff1d(full_original_fit,original_fit)
    assert set(frame.id.iloc[excluded_fit])==set(frozen['excluded_original_fit_ids'])
    synthetic_fit=np.arange(len(original),len(frame))
    assert not set(aug.model)&excluded_labels
    assert len(original_fit)==1535 and len(synthetic_fit)==7310
    splits['fit']=np.concatenate([original_fit,synthetic_fit])
    assert frame.id.is_unique and set(frame.id.iloc[splits['fit']]).isdisjoint(frame.id.iloc[np.r_[splits['dev'],splits['holdout']]])
    assert set(aug.prompt_id).isdisjoint(original.prompt_id)
    assert set(aug.source_prompt_group)=={''}
    y=frame.model.map({v:i for i,v in enumerate(labels)}).to_numpy(dtype=np.int64)
    original_counts=np.bincount(y[full_original_fit],minlength=18)
    ctx=dict(frame=frame,splits=splits,y=y,labels=labels,original_fit=original_fit,synthetic_fit=synthetic_fit,
             original_counts=original_counts,original_weight_rows=len(full_original_fit),full_original_fit=full_original_fit,excluded_fit=excluded_fit,original_rows=len(original),frozen=frozen)
    protocol=dict(frozen_sha256=digest(CAMPAIGN/'frozen.json'),core_sha256=digest(EXPERIMENT_SOURCE/'core.py'),
                  notebook_sha256=digest(ROOT/'notebooks/convergencia/qwen_augmentation_sin_glm.ipynb'),
                  lora_spec=LORA_SPEC,policy=frozen['policy'],labels=labels,partitions=frozen['partitions'],
                  original_fit_ids=frame.id.iloc[original_fit].tolist(),synthetic_fit_ids=frame.id.iloc[synthetic_fit].tolist(),
                  original_class_weights=(len(full_original_fit)/(18*original_counts)).tolist(),
                  excluded_training_labels=sorted(excluded_labels),excluded_original_fit_ids=frame.id.iloc[excluded_fit].tolist(),
                  baseline_development_predictions_sha256=digest(CAMPAIGN/'control/encoder/development.npz'),
                  baseline_holdout_predictions_sha256=digest(CAMPAIGN/'control/holdout_predictions.npz'),
                  environment={name:__import__('importlib.metadata',fromlist=['version']).version(name)
                    for name in ['torch','transformers','peft','bitsandbytes','accelerate']})
    immutable_json(CAMPAIGN/'protocol.json',protocol)
    ctx['parent_protocol_sha256']=digest(CAMPAIGN/'protocol.json')
    return ctx


def cycle_draw(indices,start,count,stream):
    result=[]
    for position in range(start,start+count):
        epoch,offset=divmod(position,len(indices))
        # Original stream deliberately reproduces the historical control ordering.
        seed=LORA_SPEC['seed']+epoch if stream==0 else np.random.SeedSequence([LORA_SPEC['seed'],stream,epoch])
        result.append(int(np.random.default_rng(seed).permutation(indices)[offset]))
    return np.array(result,dtype=np.int64)


def sampler_indices(ctx,step):
    original=cycle_draw(ctx['original_fit'],step*8,8,0)
    synthetic=ctx['synthetic_fit']
    if ctx['variant']=='natural':extra=cycle_draw(synthetic,step*8,8,1)
    elif ctx['variant']=='balanced':
        classes=np.unique(ctx['y'][synthetic]);extra=[]
        for position in range(step*8,step*8+8):
            cycle,offset=divmod(position,len(classes))
            label=int(np.random.default_rng(np.random.SeedSequence([44,2,cycle])).permutation(classes)[offset])
            candidates=synthetic[ctx['y'][synthetic]==label]
            extra.append(cycle_draw(candidates,cycle,1,100+label)[0])
        extra=np.array(extra,dtype=np.int64)
    else:raise ValueError(ctx['variant'])
    return np.stack([original,extra],axis=1).reshape(-1)


def configure_augmentation(ctx,variant):
    global OUT,ENCODER_PATH,CURRENT_ARM,TRAINING_VARIANT
    assert variant in ['natural','balanced']
    CURRENT_ARM='many8_mean';TRAINING_VARIANT=variant
    OUT=CAMPAIGN/variant;OUT.mkdir(exist_ok=True)
    ENCODER_PATH=OUT/'encoder';ENCODER_PATH.mkdir(exist_ok=True)
    result=dict(ctx,variant=variant)
    protocol=dict(parent_protocol_sha256=ctx['parent_protocol_sha256'],variant=variant,lora=LORA_SPEC,
                  frozen_sha256=digest(CAMPAIGN/'frozen.json'),code_sha256=digest(EXPERIMENT_SOURCE/'core.py'),
                  initialization='Fresh LoRA and many8 mean head, original factories/seed unchanged; never resume historical control adapters.')
    immutable_json(OUT/'protocol.json',protocol)
    result['protocol_sha256']=digest(OUT/'protocol.json')
    return result


def sampler_audit(ctx):
    results={}
    for variant in ['natural','balanced']:
        c=dict(ctx,variant=variant)
        stream=np.concatenate([sampler_indices(c,s) for s in range(300)])
        assert len(stream)==4800 and set(stream)<=set(ctx['splits']['fit'])
        assert np.array_equal(stream[0::2],cycle_draw(ctx['original_fit'],0,2400,0))
        assert set(stream[1::2])<=set(ctx['synthetic_fit'])
        assert not set(stream)&set(np.r_[ctx['splits']['dev'],ctx['splits']['holdout'],ctx['excluded_fit']])
        assert not set(ctx['frame'].model.iloc[stream])&set(ctx['frozen']['excluded_training_labels'])
        counts=np.bincount(ctx['y'][stream[1::2]],minlength=18)
        if variant=='balanced':
            eligible=np.unique(ctx['y'][ctx['synthetic_fit']]);assert np.ptp(counts[eligible])<=1
        # Fresh random access must reproduce the exact suffix used on resume.
        assert np.array_equal(np.concatenate([sampler_indices(c,s) for s in range(137,300)]),stream[137*16:])
        save_npz(CAMPAIGN/f'{variant}_planned_schedule.npz',indices=stream.reshape(300,16),ids=ctx['frame'].id.iloc[stream].to_numpy(dtype=str))
        results[variant]=dict(steps=300,original_exposures=2400,synthetic_exposures=2400,
            synthetic_by_model=dict(zip(ctx['labels'],counts.tolist())),unique_original_rows=len(set(stream[0::2])),unique_synthetic_rows=len(set(stream[1::2])))
    save_json(CAMPAIGN/'sampler_audit.json',dict(passed=True,zero_reserved_exposure=True,resume_suffix_exact=True,arms=results))
    return results


def audit_selected(ctx):
    complete=json.loads((ENCODER_PATH/'complete.json').read_text())
    assert complete['protocol_sha256']==ctx['protocol_sha256']
    assert digest(ENCODER_PATH/'selected.pt')==complete['checkpoint_sha256']
    ck=torch.load(ENCODER_PATH/'selected.pt',map_location='cpu',weights_only=False)
    resume=torch.load(ENCODER_PATH/'resume.pt',map_location='cpu',weights_only=False)
    assert ck['protocol_sha256']==resume['protocol_sha256']==ctx['protocol_sha256']
    assert ck['step']==complete['selected_step'] and resume['step']==complete['optimizer_steps']==300
    assert all(k in resume for k in ['optimizer','python_rng','numpy_rng','torch_rng','cuda_rng'])
    with np.load(ENCODER_PATH/'training_exposure.npz',allow_pickle=False) as exposed:
        assert exposed['ids'].tolist()==ctx['frame'].id.tolist()
        expected=np.bincount(np.concatenate([sampler_indices(ctx,s) for s in range(resume['step'])]),minlength=len(ctx['frame']))
        assert np.array_equal(exposed['counts'],expected) and np.array_equal(resume['observed'],expected)
        assert not expected[np.r_[ctx['splits']['dev'],ctx['splits']['holdout'],ctx['excluded_fit']]].any()
    with np.load(ENCODER_PATH/'development.npz',allow_pickle=False) as pred:
        assert pred['ids'].tolist()==ctx['frame'].id.iloc[ctx['splits']['dev']].tolist()
        assert np.array_equal(pred['targets'],ctx['y'][ctx['splits']['dev']])
        assert np.isfinite(pred['probabilities']).all() and np.allclose(pred['probabilities'].sum(1),1,atol=1e-5)
        dev=metrics(pred['targets'],pred['probabilities'])
        assert abs(dev['balanced_accuracy']-complete['best_development_ba'])<1e-10
    del ck,resume;gc.collect()
    report=dict(passed=True,selected_sha256=complete['checkpoint_sha256'],resume_sha256=digest(ENCODER_PATH/'resume.pt'),
                zero_reserved_exposure=True,exposure_schedule_exact=True,optimizer_and_rng_present=True,development=dev)
    save_json(OUT/'selection_audit.json',report)
    return dict(complete=complete,audit=report)


def probability_metrics(y,p,labels):
    assert p.shape==(len(y),len(labels)) and np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5)
    result=metrics(y,p);result['macro_f1']=float(f1_score(y,p.argmax(1),average='macro',zero_division=0))
    precision,recall,f1,support=precision_recall_fscore_support(y,p.argmax(1),labels=np.arange(18),zero_division=0)
    result['per_class']={label:dict(precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),support=int(support[i])) for i,label in enumerate(labels)}
    result['macro_precision']=float(np.mean(precision))
    result['confusion_matrix']=confusion_matrix(y,p.argmax(1),labels=np.arange(18)).tolist()
    return result


def evaluate_augmentation(ctx):
    assert (CAMPAIGN/'selections.json').exists()
    model,head,tokenizer=new_lora(training=False)
    ck=torch.load(ENCODER_PATH/'selected.pt',map_location='cpu',weights_only=False)
    assert ck['protocol_sha256']==ctx['protocol_sha256']
    set_peft_model_state_dict(model,ck['adapter']);head.load_state_dict(ck['head'])
    model.eval();head.eval();tokens=tokenize_qwen(ctx,tokenizer)
    held=ctx['splits']['holdout'];pred=[]
    with torch.inference_mode():
        for start in range(0,len(held),2):
            pred.append(qwen_readout(model,head,tokens,held[start:start+2],tokenizer).softmax(1).cpu().numpy())
    probabilities=np.concatenate(pred)
    save_npz(OUT/'holdout_predictions.npz',probabilities=probabilities,targets=ctx['y'][held],ids=ctx['frame'].id.iloc[held].to_numpy(dtype=str),labels=np.asarray(ctx['labels']))
    del model,head,tokenizer,ck,tokens;gc.collect();torch.cuda.empty_cache()
    return probabilities


def final_results(ctx,sealed):
    assert digest(CAMPAIGN/'selections.json')==sealed
    held=ctx['splits']['holdout'];y=ctx['y'][held]
    with np.load(CAMPAIGN/'control/holdout_predictions.npz',allow_pickle=False) as a:
        assert a['ids'].tolist()==ctx['frame'].id.iloc[held].tolist() and a['labels'].tolist()==ctx['labels']
        control=a['probabilities']
    result=dict(status='complete',control=probability_metrics(y,control,ctx['labels']),arms={},selection_sha256=sealed,
                scope='Historical holdout, one seed, fixed compute pilot; no hidden Kaggle score or convergence claim.')
    with np.load(CAMPAIGN/'control/encoder/development.npz',allow_pickle=False) as a:
        assert a['ids'].tolist()==ctx['frame'].id.iloc[ctx['splits']['dev']].tolist()
        control_dev=metrics(ctx['y'][ctx['splits']['dev']],a['probabilities'])
    for variant in ['natural','balanced']:
        c=configure_augmentation(ctx,variant);audit_selected(c)
        with np.load(OUT/'holdout_predictions.npz',allow_pickle=False) as a:
            assert a['ids'].tolist()==ctx['frame'].id.iloc[held].tolist() and np.array_equal(a['targets'],y)
            probabilities=a['probabilities']
        comparison=paired_comparison(ctx,control,probabilities);comparison.pop('next_seed_eligible',None)
        complete=json.loads((ENCODER_PATH/'complete.json').read_text())
        delta=100*(complete['best_development_ba']-control_dev['balanced_accuracy'])
        result['arms'][variant]=dict(holdout=probability_metrics(y,probabilities,ctx['labels']),comparison=comparison,
            development_delta_pp=delta,development_expansion_eligible=delta>=1.,encoder=complete,
            predictions_sha256=digest(OUT/'holdout_predictions.npz'))
    result['matched_controls']={}
    glm_mask=np.isin(y,[ctx['labels'].index(label) for label in ctx['frozen']['excluded_training_labels']])
    assert glm_mask.sum()==60
    for variant in ['natural','balanced']:
        baseline=CAMPAIGN/'matched_controls'/variant
        with np.load(baseline/'holdout_predictions.npz') as a,np.load(CAMPAIGN/variant/'holdout_predictions.npz') as b:
            assert a['ids'].tolist()==b['ids'].tolist()==ctx['frame'].id.iloc[held].tolist()
            assert a['labels'].tolist()==b['labels'].tolist()==ctx['labels']
            previous=a['probabilities'];current=b['probabilities']
        comparison=paired_comparison(ctx,previous,current);comparison.pop('next_seed_eligible',None)
        previous_dev=json.loads((baseline/'encoder/complete.json').read_text())['best_development_ba']
        arm=result['arms'][variant]
        delta=100*(arm['encoder']['best_development_ba']-previous_dev)
        arm['matched_comparison']=comparison
        arm['matched_development_delta_pp']=delta
        arm['development_expansion_eligible']=delta>=1.
        arm['holdout_groups']={name:dict(rows=int(mask.sum()),accuracy=float((current.argmax(1)[mask]==y[mask]).mean()),baseline_accuracy=float((previous.argmax(1)[mask]==y[mask]).mean())) for name,mask in [('glm',glm_mask),('other_models',~glm_mask)]}
        result['matched_controls'][variant]=probability_metrics(y,previous,ctx['labels'])
    result['exclusion']=dict(labels=ctx['frozen']['excluded_training_labels'],original_fit_removed=192,synthetic_removed=12,output_classes=18,glm_evaluated=True)
    with np.load(CAMPAIGN/'natural/holdout_predictions.npz') as a, np.load(CAMPAIGN/'balanced/holdout_predictions.npz') as b:
        comp=paired_comparison(ctx,a['probabilities'],b['probabilities']);comp.pop('next_seed_eligible',None)
        result['balanced_vs_natural']=comp
    assert digest(CAMPAIGN/'selections.json')==sealed
    save_json(CAMPAIGN/'results.json',result)
    save_json(CAMPAIGN/'final_audit.json',dict(passed=True,selected_before_holdout=True,selection_sha256=sealed,
        source_sha256=digest(EXPERIMENT_SOURCE/'core.py'),frozen_sha256=digest(CAMPAIGN/'frozen.json'),
        zero_dev_and_holdout_exposure=True,exposure_schedule_exact=True,automatic_expansion=False,
        results_sha256=digest(CAMPAIGN/'results.json')))
    save_json(ROOT/'reports/augmentation_no_glm_results_20261117.json',result)
    return result


def run_augmentation(preflight_only=False):
    if (CAMPAIGN/'USER_PAUSED.json').exists():raise RuntimeError('User pause: explicit resume required')
    with follow_lock('gpu'):
        ctx=augmentation_context();sampler_audit(ctx)
        if (CAMPAIGN/'final_audit.json').exists():
            audit=json.loads((CAMPAIGN/'final_audit.json').read_text());assert audit['passed']
            assert digest(CAMPAIGN/'results.json')==audit['results_sha256']
            return json.loads((CAMPAIGN/'results.json').read_text())
        with follow_gpu_lock():
            for variant in ['natural','balanced']:
                if (CAMPAIGN/'USER_PAUSED.json').exists():raise RuntimeError('User requested pause')
                c=configure_augmentation(ctx,variant)
                preflight=OUT/'lora_preflight.json'
                if preflight.exists():
                    p=json.loads(preflight.read_text());assert p['passed'] and p['protocol_sha256']==c['protocol_sha256']
                else:
                    follow_status('gpu','preflight',variant=variant);lora_preflight(c)
                if preflight_only:continue
                follow_status('gpu','training',variant=variant);train_encoder(c);audit_selected(c)
            if preflight_only:return {'preflight_only':True}
            selections={}
            for variant in ['natural','balanced']:
                c=configure_augmentation(ctx,variant);selections[variant]=audit_selected(c)
            immutable_json(CAMPAIGN/'selections.json',selections);sealed=digest(CAMPAIGN/'selections.json')
            for variant in ['natural','balanced']:
                c=configure_augmentation(ctx,variant)
                if not (OUT/'holdout_predictions.npz').exists():
                    follow_status('gpu','evaluating_selected',variant=variant);evaluate_augmentation(c)
            result=final_results(ctx,sealed)
        follow_status('gpu','complete',arms=2,automatic_expansion=False)
        return result
