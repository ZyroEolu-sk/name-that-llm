// Recover exact original source via UI Copy; never submits prompts.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),{execFileSync}=require('node:child_process');
const ROOT=path.resolve(__dirname,'../../..');process.chdir(ROOT);
const {chromium}=require(process.env.PLAYWRIGHT_MODULE);
const {copyGensparkMarkdown}=require('../../../tools/genspark_response_source.cjs');
const {genspark}=require('../../../tools/collect_augmentation_pilot.cjs');
const {problems,parseCSV,textHash}=require('../../../tools/generate_browser_batch.cjs');
const BASE=path.join(ROOT,'data/augmentation/pilot_v006_six_areas'),OUT=path.join(ROOT,'reports/augmentation_resume_20261116');
const model='gemini-3.7-flash',lock=path.join(BASE,'.browser.'+model+'.runner.lock');
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const save=(p,r)=>{const t=p+'.tmp';fs.writeFileSync(t,JSON.stringify(r,null,2)+'\n');fs.renameSync(t,p);};
(async()=>{
 const owner=JSON.parse(fs.readFileSync(lock));if(owner.review_token!==process.argv[2])throw Error('Review lock token mismatch');
 save(lock,{...owner,pid:process.pid});let browser;const state={pid:process.pid,started_utc:new Date().toISOString(),submitted:false,new_generations:0,recovered:[],skipped:[]};
 const publish=()=>save(path.join(OUT,'genspark_recovery_state.json'),{...state,updated_utc:new Date().toISOString()});
 try{
  const known=new Set();for(const name of fs.readdirSync(path.join(ROOT,'data/augmentation'))){const f=path.join(ROOT,'data/augmentation',name,'samples.csv');if(fs.existsSync(f))for(const r of parseCSV(fs.readFileSync(f,'utf8')))known.add(textHash(r.text));}
  for(const file of ['data/train.csv','data/test.csv'])for(const r of parseCSV(fs.readFileSync(file,'utf8')))known.add(textHash(r.text));
  const candidates=fs.readdirSync(path.join(BASE,'responses')).filter(n=>n.startsWith(model+'__')).map(n=>({file:path.join(BASE,'responses',n),r:JSON.parse(fs.readFileSync(path.join(BASE,'responses',n)))})).filter(({r})=>r.disposition==='rejected'&&!r.provider_error&&r.reasons.length&&r.reasons.every(x=>['not_single_paragraph','word_count_outside_40_250','word_count_out_of_range'].includes(x))&&r.conversation_url?.startsWith('https://www.genspark.ai/agents?id='));
  state.candidates=candidates.length;publish();browser=await chromium.connectOverCDP('http://127.0.0.1:9227');const page=await browser.contexts()[0].newPage();page.setDefaultTimeout(15000);
  for(const {file,r} of candidates){
   const original=sha(file);try{
    const request=JSON.parse(fs.readFileSync(path.join(BASE,'requests',r.id+'.json')));if(request.prompt!==r.prompt||request.model!==model)throw Error('Request mismatch');
    await page.goto(r.conversation_url,{waitUntil:'domcontentloaded',timeout:30000});await page.locator('.answer-markdown').waitFor();const a=genspark(page);await a.verify();await a.verifyPrompt(r.prompt);
    const first=await copyGensparkMarkdown(page),second=await copyGensparkMarkdown(page);
    if(first.text!==second.text||first.evidence.rendered_text!==r.text.trim())throw Error('Original generation mismatch');
    const reasons=problems(first.text,known);if(reasons.length)throw Error('Source validation: '+JSON.stringify(reasons));
    if(sha(file)!==original)throw Error('Concurrent response change');
    const stamp=new Date().toISOString(),history=path.join(BASE,'attempt_history',r.id,'source_recapture_'+stamp.replace(/[^0-9TZ]/g,''));fs.mkdirSync(history,{recursive:true});const artifacts=[];
    for(const kind of ['requests','responses','raw']){const source=path.join(BASE,kind,r.id+'.json');if(fs.existsSync(source)){const target=path.join(history,kind+'.json');fs.copyFileSync(source,target,fs.constants.COPYFILE_EXCL);artifacts.push({original:path.relative(ROOT,source),archived:path.relative(ROOT,target),sha256:sha(source)});}}
    save(path.join(history,'archive_manifest.json'),{utc:stamp,resubmitted:false,new_generation:false,artifacts});
    const record={...r,text:first.text,text_sha256:textHash(first.text),word_count:first.text.split(/\s+/u).length,disposition:'accepted',reasons:[],response_capture:first.evidence,recovered_at:stamp,recovery_kind:'source_recapture_same_generation',previous_capture_history:path.relative(ROOT,history),resubmitted:false};
    save(path.join(BASE,'raw',r.id+'.json'),record);save(file,record);known.add(record.text_sha256);state.recovered.push({id:r.id,word_count:record.word_count});
    execFileSync('/home/sheng/venvs/ml/bin/python',['-B','-m','tools.expand_augmentation','status'],{stdio:'ignore'});console.log('recovered',r.id,record.word_count);
   }catch(e){state.skipped.push({id:r.id,reason:e.message});console.log('preserved',r.id,e.message);}
   publish();
  }
  state.status='complete';publish();
 }finally{if(browser)await browser.close();if(JSON.parse(fs.readFileSync(lock)).pid===process.pid)fs.unlinkSync(lock);}
})().catch(e=>{console.error(e);process.exitCode=1;});
