"""Smoke-test exact dataset models via authenticated official CLIs; no training writes."""
import concurrent.futures, json, os, subprocess, tempfile, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/cli_access_20261105'
PROMPT='Write one English sentence explaining why libraries are useful. Return only the sentence. Do not use tools.'
MODELS=['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra']
def probe(model):
    dest=OUT/(model+'.json')
    # Reutilizamos el resultado guardado para evitar otra consulta al proveedor.
    if dest.exists():
        d=json.loads(dest.read_text());print(model,d['status'],flush=True);return d
    env={k:v for k,v in os.environ.items() if k not in ('CLAUDECODE','CLAUDE_CODE_ENTRYPOINT')}
    if model.startswith('claude'):
        cmd=['/home/sheng/.local/bin/claude','-p','--model',model,'--output-format','json','--no-session-persistence','--tools','','--setting-sources','','--system-prompt','You are a helpful writing assistant.',PROMPT]
    else:
        cmd=['/home/sheng/.local/bin/codex','exec','--json','-m',model,'--skip-git-repo-check','-s','read-only','-c','features.plugins=false','-c','features.apps=false','-c','features.memories=false',PROMPT]
    record={'requested_model':model,'prompt':PROMPT,'training_eligible':False}
    try:
        with tempfile.TemporaryDirectory(prefix='llm-access-') as tmp:
            r=subprocess.run(cmd,cwd=tmp,env=env,capture_output=True,text=True,timeout=100)
        (OUT/(model+'.stdout')).write_text(r.stdout)
        record.update(exit_code=r.returncode,stderr=r.stderr[-1500:])
        if model.startswith('claude'):
            result=json.loads(r.stdout)
            record.update(text=result.get('result',''),model_usage=result.get('modelUsage',{}))
            record['status']='responded' if r.returncode==0 and record['text'] and not result.get('is_error') else 'failed'
        else:
            events=[json.loads(l) for l in r.stdout.splitlines() if l.strip().startswith('{')]
            record['text']='\n'.join(e['item'].get('text','') for e in events if e.get('type')=='item.completed' and e.get('item',{}).get('type')=='agent_message')
            record['errors']=[e for e in events if e.get('type') in ('error','turn.failed')]
            record['status']='responded_configured_model' if r.returncode==0 and record['text'] and not record['errors'] else 'failed'
    except Exception as e:
        record.update(status='failed',error=str(e)[:1500])
    dest.write_text(json.dumps(record,indent=2)+'\n')
    print(model,record['status'],flush=True)
    return record
if __name__=='__main__':
    if '--claude-retry' in sys.argv:
        OUT=ROOT/'outputs/claude_access_renewed_20261105'
        MODELS=[m for m in MODELS if m.startswith('claude')]
    OUT.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(probe,MODELS))
