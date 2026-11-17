const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),vm=require('node:vm');
const lib=require('../tools/generate_browser_batch.cjs');
function fixture(t){
 const out=fs.mkdtempSync(path.join(os.tmpdir(),'llm-browser-test-'));
 t.after(()=>fs.rmSync(out,{recursive:true,force:true}));
 for(const d of ['requests','responses'])fs.mkdirSync(path.join(out,d));
 const models=['qwen3.8-max','glm-5.3'];
 const jobs=models.map(model=>({id:model+'__p1',model,prompt_id:'p1',prompt:'Write one paragraph.'}));
 return {out,plan:{batch_id:'test',models,jobs,label_status:lib.STATUS}};
}
function record(job,text='A complete response.'){
 return {...job,text,text_sha256:lib.textHash(text),selected_model:lib.MODELS[job.model].label,
 label_status:lib.STATUS,disposition:'accepted'};
}
test('CSV handles embedded commas, escaped quotes and multiline texts',()=>{
 assert.deepEqual(lib.parseCSV('id,text\r\n1,"a,b"\r\n2,"a ""quote""\nnext"\r\n'),
  [{id:'1',text:'a,b'},{id:'2',text:'a "quote"\nnext'}]);
 assert.throws(()=>lib.parseCSV('id,text\n1,"unfinished'),/Unterminated/);
 assert.throws(()=>lib.parseCSV('id,text\n1,a,extra'),/width/);
});
test('only exact supported model IDs and bounded request counts',()=>{
 assert.throws(()=>lib.options(['--models','gemini-3.7-flash']),/exact/);
 assert.throws(()=>lib.options(['--models','glm-5.3,glm-5.3']),/unique/);
 for(const v of ['0','51','2.5','NaN'])assert.throws(()=>lib.options(['--limit',v]));
 const p=lib.makePlan(lib.options(['--limit','2','--models','qwen3.8-max,glm-5.3']));
 assert.equal(p.jobs.length,4);
 assert.equal(p.jobs[0].prompt,p.jobs[1].prompt);
 assert.notEqual(p.jobs[0].id,p.jobs[1].id);
 assert.equal(p.jobs[0].prompt_id,p.jobs[1].prompt_id);
});
test('validation quarantines duplicates, lengths, lists and multiple paragraphs',()=>{
 const text=Array(50).fill('word').join(' ');
 assert.deepEqual(lib.problems(text,new Set()),[]);
 assert.ok(lib.problems(text,new Set([lib.textHash(text)])).includes('duplicate_text'));
 assert.ok(lib.problems('short',new Set()).includes('word_count_outside_40_250'));
 assert.ok(lib.problems(text+'\n\n'+text,new Set()).includes('not_single_paragraph'));
 assert.ok(lib.problems('- '+text,new Set()).includes('heading_or_list'));
 assert.equal(lib.textHash('A \n B'),lib.textHash('a b'));
});
test('only complete shared prompt cells are exported',t=>{
 const {out,plan}=fixture(t);
 const first=record(plan.jobs[0]);
 fs.writeFileSync(lib.paths(out,first.id).response,JSON.stringify(first));
 assert.equal(lib.summarize(out,plan,true).exported_rows,0);
 assert.equal(lib.parseCSV(fs.readFileSync(path.join(out,'train.csv'),'utf8')).length,0);
 const second=record(plan.jobs[1],'A different response.');
 fs.writeFileSync(lib.paths(out,second.id).response,JSON.stringify(second));
 assert.equal(lib.summarize(out,plan,true).exported_rows,2);
 const rows=lib.parseCSV(fs.readFileSync(path.join(out,'train.csv'),'utf8'));
 assert.equal(rows.length,2);assert.equal(rows[0].label_status,lib.STATUS);
 assert.ok(rows.every(r=>r.id.startsWith('test_')));
});
test('rejected responses do not complete a shared cell',t=>{
 const {out,plan}=fixture(t);
 for(const [i,j] of plan.jobs.entries()){
  const r=record(j,'different '+i);if(i===1)r.disposition='rejected';
  fs.writeFileSync(lib.paths(out,j.id).response,JSON.stringify(r));
 }
 const summary=lib.summarize(out,plan);
 assert.equal(summary.accepted,1);assert.equal(summary.rejected,1);assert.equal(summary.exported_rows,0);
});
test('saved prompt and model evidence cannot silently change',t=>{
 const {plan}=fixture(t),r=record(plan.jobs[0]);
 for(const key of ['model','prompt','selected_model','text','label_status'])
  assert.throws(()=>lib.checkRecord({...r,[key]:'changed'},plan.jobs[0]),/Invalid/);
});
test('pending requests stop resumption before connecting or resending',async t=>{
 const {out,plan}=fixture(t),j=plan.jobs[0];
 fs.writeFileSync(lib.paths(out,j.id).request,JSON.stringify(j));
 assert.equal(lib.pending(out,plan).length,1);
 await assert.rejects(lib.run({out},plan),/Pending requests require inspection/);
 assert.equal(fs.existsSync(path.join(out,'.runner.lock')),false);
 assert.equal(fs.existsSync(lib.paths(out,j.id).response),false);
});
test('batch locks prevent simultaneous runners',async t=>{
 const {out,plan}=fixture(t);
 fs.writeFileSync(path.join(out,'.runner.lock'),'existing');
 await assert.rejects(lib.run({out},plan),/EEXIST/);
 assert.equal(fs.readFileSync(path.join(out,'.runner.lock'),'utf8'),'existing');
});
for(const filename of ['probe_aistudio_browser.cjs','probe_aistudio_flash.cjs']){
 test(filename+' never resends an outstanding probe',async()=>{
  const errors=[];let navigations=0,closed=false;
  const page={url:()=> 'https://aistudio.google.com/',setDefaultTimeout(){},goto(){navigations++;throw Error('Unexpected navigation');}};
  const browser={contexts:()=>[{pages:()=>[page],newPage:async()=>page}],close:async()=>{closed=true;}};
  const sandbox={require(name){
   if(name.includes('playwright'))return {chromium:{connectOverCDP:async()=>browser}};
   if(name==='node:fs')return {existsSync:p=>p.endsWith('_request.json')};
   return require(name);
  },__dirname:path.resolve(__dirname,'../tools'),process:{env:{},argv:['node',filename,'gemini-3.6-flash']},
   console:{log(){},error:e=>errors.push(e)},setTimeout};
  vm.runInNewContext(fs.readFileSync(path.resolve(__dirname,'../tools',filename),'utf8'),sandbox);
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(sandbox.process.exitCode,1);assert.match(errors.join(' '),/Pending request/);
  assert.equal(navigations,0);assert.equal(closed,true);
 });
}

test('explicit provider errors are detected before waiting for a response',async()=>{
 const page={
  getByRole:()=>({isVisible:async()=>false}),
  locator:selector=>{assert.equal(selector,'.model-error');return {count:async()=>1,allInnerTexts:async()=>['Permiso denegado.']};}
 };
 await assert.rejects(lib.adapter(page,'gemini-3.1-pro-preview').wait(),
  error=>error.provider_error==='Permiso denegado.');
});
test('capture mode cannot submit new jobs or target a nonpending ID',async t=>{
 assert.throws(()=>lib.options(['--run','--capture-pending','job']),/Choose/);
 const {out,plan}=fixture(t);
 await assert.rejects(lib.run({out,capture:'missing'},plan),/not pending/);
 assert.equal(fs.existsSync(path.join(out,'.runner.lock')),false);
});

test('Z.ai capacity errors are captured without treating the user prompt as output',async()=>{
 const page={locator:selector=>{
  if(selector==='#aliyunCaptcha-mask')return {isVisible:async()=>false};
  assert.equal(selector,'main .chat-assistant [class*="border-red-"]');
  return {count:async()=>1,allInnerTexts:async()=>['Model is currently at capacity.']};
 }};
 await assert.rejects(lib.adapter(page,'glm-5.3').wait(),
  error=>error.provider_error==='Model is currently at capacity.');
});

test('Z.ai extraction excludes expanded or collapsed thought UI and preserves final text',()=>{
 const element=(text,thinking=false)=>({nodeType:1,innerText:text,matches:selector=>thinking&&selector==='.thinking-chain-container'});
 const root={childNodes:[{nodeType:8},element('Thought Process\nprivate reasoning',true),element('The final answer mentions Thought Process literally.')]};
 assert.equal(lib.zaiFinalText(root),'The final answer mentions Thought Process literally.');
 root.childNodes.push(element('Another paragraph.'));
 assert.equal(lib.zaiFinalText(root),'The final answer mentions Thought Process literally.\n\nAnother paragraph.');
 assert.equal(lib.zaiFinalText({childNodes:[element('Thought Process',true)]}),'');
});

test('Qwen human verification pauses capture and preserves the outstanding request',async()=>{
 const page={locator:selector=>{if(selector==='#aliyunCaptcha-mask')return {isVisible:async()=>false};assert.equal(selector,'iframe#baxia-dialog-content');return {isVisible:async()=>true};}};
 await assert.rejects(lib.adapter(page,'qwen3.8-max').wait(),error=>error.verification_required===true&&!error.provider_error);
});

test('Qwen comparison candidates are quarantined with their raw evidence',async()=>{
 const candidates=['Candidate from model A','Candidate from model B'];
 const page={locator:selector=>['iframe#baxia-dialog-content','#aliyunCaptcha-mask'].includes(selector)?{isVisible:async()=>false}:{count:async()=>2,allInnerTexts:async()=>candidates},getByRole:(role,options)=>{assert.equal(options.name,'Stop');return {isVisible:async()=>false};},getByText:()=>({isVisible:async()=>false})};
 await assert.rejects(lib.adapter(page,'qwen3.8-max').wait(),error=>error.provider_error==='ambiguous_multiple_response_candidates'&&error.raw_candidates===candidates);
});
