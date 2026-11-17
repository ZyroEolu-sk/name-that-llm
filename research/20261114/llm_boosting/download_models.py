"""Download public quantized backbones, pin revisions and hash files. No GPU."""
import hashlib,json,os
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/llm_boosting_v1';OUT.mkdir(parents=True,exist_ok=True)
models=[('qwen3_8b','unsloth/Qwen3-8B-Base-bnb-4bit'),('qwen25_7b','unsloth/Qwen2.5-7B-Instruct-bnb-4bit')]
records={}
for name,repo in models:
    path=OUT/'bases'/name; manifest=path/'ntl_provenance.json'
    if manifest.exists():
        record=json.loads(manifest.read_text())
        for file,h in record['files_sha256'].items():
            with (path/file).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==h
        records[name]=record;continue
    info=HfApi().model_info(repo); revision=info.sha
    print('DOWNLOAD',name,repo,revision,flush=True)
    snapshot_download(repo,revision=revision,local_dir=path,max_workers=2,
                      allow_patterns=['*.json','*.safetensors','*.txt','*.model','README.md'])
    files={}
    for f in sorted(path.iterdir()):
        if f.is_file():
            with f.open('rb') as stream: files[f.name]=hashlib.file_digest(stream,'sha256').hexdigest()
    cfg=json.loads((path/'config.json').read_text())
    record=dict(repo=repo,revision=revision,files_sha256=files,num_hidden_layers=cfg['num_hidden_layers'],
                hidden_size=cfg['hidden_size'],model_type=cfg['model_type'],local_path=str(path.relative_to(ROOT)))
    manifest.write_text(json.dumps(record,indent=2)+'\n');records[name]=record
    print('READY',name,cfg['num_hidden_layers'],cfg['hidden_size'],flush=True)
(OUT/'model_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
