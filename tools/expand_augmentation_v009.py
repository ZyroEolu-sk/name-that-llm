"""Generate three queued waves from fit-only reconstructed official prompts."""
import argparse,ast,fcntl,hashlib,inspect,json
from collections import Counter
from pathlib import Path
import pandas as pd
from . import ROOT
from . import expand_augmentation as collector
from .augmentation_pilot import save,write_frame

OUT=ROOT/'data/augmentation/pilot_v009_reconstructed_fit_low'
SOURCE=ROOT/'data/external/reconstructed_prompts_20261116'
DATASET='https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed'
DISCUSSION='https://www.kaggle.com/competitions/name-that-llm/discussion/749455'
LENGTHS=[60,100,150,200,45,85,130,180,70,115,165,220]
MODELS=[m for m,r in collector.ROUTES.items() if r.endswith('-cli') and m!='gpt-5.5']
DOMAIN_MAP={'physics':'physics','biology':'biology','mathematics':'mathematics','philosophy':'philosophy','computer science':'computing','creative prose':'creative'}
# These are project annotations, never new official categories or verified source labels.
REVIEW={
 'p003':('mathematics','Game-theoretic equilibrium and unilateral strategic deviations.'),
 'p024':('computing','Approximate mapping: information reproduction technology and knowledge dissemination; source tag history.'),
 'p031':('philosophy','Explicit evaluative argument about the agricultural transition.'),
 'p032':('computing','Nonwritten encoding and storage of information using knotted cords.'),
 'p042':('computing','Technology-platform network effects; approximate mapping of the source economics tag.'),
 'p046':('creative','Explicit vivid dramatic prose about decipherment; historical setting retained.'),
 'p054':('creative','Explicit vivid evocative descriptive prose about a historical collapse.'),
 'p060':('philosophy','Conceptual tension between literal fidelity and meaning in translation.'),
 'p069':('creative','Reflective symbolic passage about lost cultural memory.'),
 'p070':('computing','Human and machine intelligence collaborating in scientific work; approximate annotation.'),
 'p075':('creative','Explicit dramatic vivid historical passage about cryptography.'),
 'p093':('philosophy','Approximate mapping: interpretation of evidence and a civilization-origin narrative; source tag history.'),
 'p095':('philosophy','Conceptual account of money as a social institution supported by collective trust.'),
 'p098':('biology','Hedonic adaptation explained through evolutionary psychology.'),
 'p102':('mathematics','Collective-action game with individual and shared payoffs.'),
 'p110':('creative','Explicit evocative descriptive prose about wayfinding.'),
 'p124':('creative','Evocative prose about a mysterious manuscript and imagined interpretations.'),
 'p125':('philosophy','Reflection on human significance relative to deep time.'),
 'p132':('philosophy','Approximate mapping of a socioeconomic explanatory concept; source tag economics, not an official area.'),
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def install_export():
    """Keep verified collector logic, replacing only old fixed-size coverage counters."""
    code=inspect.getsource(collector.export)
    changes={
        "'planned': 40,":"'planned': sum(j['model']==m and j['domain']==d for j in plan['jobs']),",
        "'planned_subtopics': 10,":"'planned_subtopics': len({j['subtopic'] for j in plan['jobs'] if j['model']==m and j['domain']==d}),",
        "'planned': 240,":"'planned': sum(j['model']==m for j in plan['jobs']),",
        "return summary":"summary['all_cells_resolved'] = len(outcomes) == len(plan['jobs'])\n        summary['waves'] = 3\n        pilot.save(OUT / 'manifest.json', summary)\n        return summary",
    }
    for old,new in changes.items():assert code.count(old)==1,(old,code.count(old));code=code.replace(old,new)
    exec(compile(code,str(__file__)+':dynamic_coverage_export','exec'),collector.__dict__)

def prepare():
    original=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False)
    partition=ROOT/'outputs/ideas_convergence_v1/originals/protocol.json'
    protocol=json.loads(partition.read_text());byid=original.set_index('id')
    groups={k:set(byid.loc[ids,'prompt_id']) for k,ids in protocol['partitions'].items()}
    assert [len(groups[k]) for k in ['fit','dev','holdout']]==[96,24,30]
    assert not(groups['fit']&groups['dev'] or groups['fit']&groups['holdout'] or groups['dev']&groups['holdout'])
    sourcefile=SOURCE/'train_prompts_reconstructed.csv'
    source=pd.read_csv(sourcefile,dtype=str,keep_default_na=False)
    assert source.prompt_id.is_unique and set(source.prompt_id)==set(original.prompt_id)
    fit=source[source.prompt_id.isin(groups['fit'])].sort_values('prompt_id')
    metadata=json.loads((SOURCE/'dataset-metadata.json').read_text());metadata=metadata.get('info',metadata)
    assert any(x['name']=='CC-BY-SA-4.0' for x in metadata['licenses'])
    prompts=[]
    for repetition in range(12):
        for index,row in enumerate(fit.to_dict('records')):
            origin=row['prompt_id']
            if row['domain'] in DOMAIN_MAP:
                domain=DOMAIN_MAP[row['domain']];justification='Project normalization of the source LLM-inferred domain, not a verified official annotation.'
            else:domain,justification=REVIEW[origin]
            words=LENGTHS[(repetition//4)*4+(repetition+index)%4]
            instruction=row['inferred_prompt']
            prompts.append(dict(prompt_id=f'aug_v9_{origin}_w{words:03d}',source_prompt_group=origin,
                domain=domain,subtopic=row['topic'],topic=row['topic'],target_words=words,
                domain_justification=justification,source_domain=row['domain'],source_task_type=row['task_type'],
                inferred_prompt=instruction,reconstruction_confidence=row['confidence'],confidence_is_self_rated=True,
                reconstruction_author='pjmathematician',reconstruction_source=DATASET,reconstruction_license='CC-BY-SA-4.0',
                reconstruction_source_sha256=sha(sourcefile),wave=1+repetition//4,
                prompt=instruction+f' Write one self-contained paragraph in English of approximately {words} words. Return only the paragraph, without a title, a list, or introductory remarks.'))
    assert len(prompts)==len({p['prompt_id'] for p in prompts})==len({p['prompt'] for p in prompts})==1152
    assert {p['source_prompt_group'] for p in prompts}==groups['fit']
    assert set(p['domain'] for p in prompts)==set(collector.DOMAINS)
    old_prompts=set()
    for path in (ROOT/'data/augmentation').glob('pilot_*/prompts.csv'):
        if path.parent!=OUT:old_prompts.update(pd.read_csv(path,dtype=str,keep_default_na=False)['prompt'])
    assert old_prompts.isdisjoint(p['prompt'] for p in prompts)
    jobs=[{**p,'model':m,'training_target':m,'route':collector.ROUTES[m],'id':m+'__'+p['prompt_id']} for m in MODELS for p in prompts]
    plan=dict(schema_version=1,batch_id=OUT.name,models=MODELS,jobs=jobs,official_domains=collector.DOMAINS,
        requested_reasoning_effort='low',requested_lengths=LENGTHS,prompts_per_model=1152,waves=3,prompts_per_wave_per_model=384,
        proxy_mapping={},authorization='User asked to keep generating without uniform class distribution and then explicitly requested the reconstructed discussion prompts.',
        prompt_origin='96 fit-only per-prompt reconstructions by pjmathematician; inferred_prompt preserved verbatim, only paragraph/language/length wrapper appended.',
        source_url=DATASET,discussion_url=DISCUSSION,source_license='CC-BY-SA-4.0',source_sha256=sha(sourcefile),
        source_metadata_sha256=sha(SOURCE/'dataset-metadata.json'),partition_sha256=sha(partition),
        source_fit_groups=sorted(groups['fit']),excluded_dev_groups=sorted(groups['dev']),excluded_holdout_groups=sorted(groups['holdout']),
        global_generation_protocol_used=False,global_examples_used=False,
        domain_policy='Six project-normalized areas with explicit approximate annotations where needed; preserve original source_domain, not official recovered labels.',
        coverage_policy='No uniform author or area quota required. Three prompt waves run consecutively per available model without waiting for other authors.',
        identity_policy='Exact CLI identifiers; Claude response metadata verified; GPT configured-model evidence remains experimental. No surrogates.',
        access_policy='Existing accounts only, no purchases or new metered API setup.',
        retry_policy='One attempt per cell. Stop affected model on unknown outcome, identity, access or quota failure; never auto-replay unknown calls.',
        reasoning_policy='Explicit low; Codex rollout effort checked, effective Claude server budget unexposed.',
        collector_sha256=sha(ROOT/'tools/expand_augmentation.py'),runner_sha256=sha(Path(__file__)),
        historical_batches='New isolated v009; never modify frozen experiments or completed batches.')
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ['requests','responses','raw','blocked','workdir','attempt_history']:(OUT/name).mkdir(exist_ok=True)
    path=OUT/'plan.json'
    if path.exists():assert json.loads(path.read_text())==plan,'Plan changed; create a new version'
    else:save(path,plan)
    write_frame(OUT/'prompts.csv',pd.DataFrame(prompts))
    (OUT/'system_prompt.md').write_text(collector.claude.SYSTEM_PROMPT+'\n')
    save(OUT/'preflight.json',dict(passed=True,fit_groups=96,excluded_dev=24,excluded_holdout=30,planned=len(jobs),
        source_group_protection=True,unique_prompts=True,source_prompt_unchanged=True,global_reconstruction_meta_not_used=True,
        prompts_by_area=dict(Counter(p['domain'] for p in prompts)),models=MODELS,waves=3))
    return plan

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run-cli','status']);p.add_argument('--workers',type=int,default=3);args=p.parse_args()
    collector.OUT=OUT;install_export()
    if args.action in ['prepare','run-cli']:prepare()
    if args.action=='run-cli':
        with (OUT/'.cli.runner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            collector._run_cli(args.workers,1152,MODELS)
    else:
        r=collector.export();print(json.dumps({k:r[k] for k in ['batch_id','planned','accepted_rows','outcomes','pending_requests','all_cells_resolved']}))
if __name__=='__main__':main()
