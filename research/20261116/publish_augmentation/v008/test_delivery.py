"""Exercise publication and a concurrent collaborator against a local bare repo."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

SOURCE = Path(__file__).with_name('publish.py')
spec = importlib.util.spec_from_file_location('ntl_publisher_test', SOURCE)
pub = importlib.util.module_from_spec(spec); spec.loader.exec_module(pub); pub = pub.publisher
snapshot = Path(json.loads((pub.STATE/'prepared.json').read_text())['snapshot'])
real_state = pub.STATE

def command(*args, cwd=None):
    return subprocess.run(list(args),cwd=cwd,text=True,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout.strip()
def identity(path):
    command('git','config','user.name','Publication Test',cwd=path)
    command('git','config','user.email','test@localhost',cwd=path)

with tempfile.TemporaryDirectory(prefix='ntl-publish-delivery-') as tmp:
    root=Path(tmp);bare=root/'remote.git';seed=root/'seed';checkout=root/'publisher';other=root/'collaborator';state=root/'state';(state/'snapshots').mkdir(parents=True)
    command('git','init','--bare','--initial-branch=main',str(bare))
    command('git','init','--initial-branch=main',str(seed));identity(seed)
    (seed/'README.md').write_text('Existing collaborator documentation\n')
    (seed/'.gitignore').write_text('data/\n')
    command('git','add','README.md','.gitignore',cwd=seed);command('git','commit','-m','Initial collaborator work',cwd=seed)
    command('git','remote','add','origin',str(bare),cwd=seed);command('git','push','-u','origin','main',cwd=seed)
    command('git','clone',str(bare),str(checkout));identity(checkout)
    full=state/'snapshots/full';partial=state/'snapshots/partial';shutil.copytree(snapshot,full);shutil.copytree(snapshot,partial)
    rows=pub.read_csv(partial/'samples.csv')[:-1];ids={r['id'] for r in rows}
    pub.write_csv(partial/'samples.csv',rows,list(rows[0]))
    provenance=[json.loads(line) for line in (partial/'provenance.jsonl').read_text().splitlines()]
    (partial/'provenance.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in provenance if r['id'] in ids))
    counts=Counter((r['model'],r['source_batch'],r['domain']) for r in rows)
    pub.write_csv(partial/'coverage.csv',[dict(model=m,source_batch=b,domain=d,rows=n) for (m,b,d),n in sorted(counts.items())],['model','source_batch','domain','rows'])
    m=json.loads((partial/'manifest.json').read_text());m['accepted_rows']=len(rows);m['rows_by_source_batch']=dict(Counter(r['source_batch'] for r in rows));m['rows_by_model']={model:sum(r['model']==model for r in rows) for model in m['class_labels']}
    m['files_sha256']={name:pub.sha(partial/name) for name in m['files_sha256']};m['content_digest']=pub.sha_bytes(json.dumps(m['files_sha256'],sort_keys=True).encode());pub.save(partial/'manifest.json',m)
    pub.STATE=state;pub.CLONE=checkout;pub.REMOTE=str(bare)
    first=pub.publish(partial);assert first['added_rows']==len(rows) and first['remote_verified']
    command('git','clone',str(bare),str(other));identity(other)
    original_git=pub.git;injected=[]
    def racing_git(*args,**kwargs):
        if args and args[0]=='push' and not injected:
            (other/'README.md').write_text('New collaborator work must survive\n')
            command('git','add','README.md',cwd=other);command('git','commit','-m','Concurrent collaborator update',cwd=other);command('git','push','origin','main',cwd=other);injected.append(True)
        return original_git(*args,**kwargs)
    pub.git=racing_git
    second=pub.publish(full);assert second['added_rows']==1 and second['remote_verified']
    assert injected and (checkout/'README.md').read_text()=='New collaborator work must survive\n'
    assert pub.git('status','--porcelain')==''
    head=pub.git('rev-parse','HEAD');third=pub.publish(full);assert third['status']=='up_to_date' and pub.git('rev-parse','HEAD')==head
    try:pub.publish(partial);raise AssertionError('Removal should be refused')
    except pub.ReviewRequired:pass
    assert pub.git('rev-parse','HEAD')==head and pub.git('status','--porcelain')==''
    report=dict(passed=True,local_bare_remote_only=True,initial_publish_verified=True,incremental_publish_verified=True,concurrent_collaborator_commit_preserved=True,no_op_creates_no_commit=True,row_removal_refused=True)
    pub.save(real_state/'delivery_test.json',report);print(json.dumps(report))
