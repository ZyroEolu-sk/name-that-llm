// Additional exact official bots, existing free points only, no purchases.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {execFile}=require('node:child_process'),{promisify}=require('node:util');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');
const {problems,parseCSV}=require('./generate_browser_batch.cjs');
const ROOT=path.resolve(__dirname,'..'),BASE=path.join(ROOT,'data/augmentation/pilot_v006_six_areas'),OUT=path.join(ROOT,'data/augmentation/pilot_v006_poe');
const PYTHON='/home/sheng/venvs/ml/bin/python',exec=promisify(execFile);
const BOTS={'gpt-5.5':['GPT-5.5','openai'],'kimi-k3':['Kimi-K3','moonshotai'],'glm-5.3':['GLM-5.3','zai'],'glm-5.3-flash':['GLM-5.3-Flash','zai'],'gemini-3.7-flash':['Gemini-3.7-Flash','google']};
const sleep=ms=>new Promise(r=>setTimeout(r,ms)),now=()=>new Date().toISOString();
const hash=t=>crypto.createHash('sha256').update(t.replace(/\s+/gu,' ').trim().toLowerCase()).digest('hex');
function save(file,value){const tmp=file+'.tmp';fs.writeFileSync(tmp,JSON.stringify(value,null,2)+'\n');fs.renameSync(tmp,file);}
const loc=(kind,id)=>path.join(OUT,kind,id+'.json');
async function exportRows(){await exec(PYTHON,['-B','-c','import sys; from pathlib import Path; from tools import expand_augmentation as e; e.OUT=Path(sys.argv[1]); e.export()',OUT],{cwd:ROOT,maxBuffer:1048576});}
function readSamples(dir){const p=path.join(dir,'samples.csv');return fs.existsSync(p)?parseCSV(fs.readFileSync(p,'utf8')):[];}
function priorOutcome(job){
 if(!fs.existsSync(path.join(BASE,'blocked',job.model+'.json')))return 'native_route_active_or_available';
 const accepted=readSamples(BASE).find(r=>r.model===job.model&&r.prompt_id===job.prompt_id);
 if(accepted)return 'already_accepted_native';
 if(fs.existsSync(path.join(BASE,'requests',job.id+'.json'))&&!fs.existsSync(path.join(BASE,'responses',job.id+'.json')))return 'native_outcome_unknown';
 return null;
}
async function collect(p,j){
 const [name,author]=BOTS[j.model];let submitted=false;
 try{
  await p.goto('https://poe.com/'+name,{waitUntil:'domcontentloaded',timeout:30000});
  // This dismisses an announcement; it does not subscribe or change a plan.
  const announcement=p.getByRole('button',{name:'Close modal',exact:true});
  if(await announcement.isVisible()){await announcement.click();await sleep(300);}
  const input=p.locator('textarea[placeholder="Message"]');await input.waitFor({timeout:15000});
  const body=await p.locator('body').innerText();
  if(!body.includes('@'+author)||!body.includes('OFFICIAL'))throw Error('Exact official bot author not confirmed');
  if(await p.locator('[class*="Message_rightSideMessageBubble"]').count())throw Error('Expected fresh conversation');
  const settings={payment:'existing free points only',requested_reasoning_effort:'low',observed_reasoning_effort:null};
  const additional=p.getByRole('button',{name:'Additional input',exact:true});
  if(await additional.isVisible()){
   await additional.click();const dialog=p.getByRole('dialog');
   for(const cb of await dialog.locator('input[type=checkbox]').all())if(await cb.isChecked()){await cb.focus();await cb.press('Space');}
   for(const select of await dialog.locator('select').all()){
    const values=await select.locator('option').evaluateAll(ns=>ns.map(n=>n.value));
    if(values.includes('low')){await select.selectOption('low');settings.observed_reasoning_effort='low';}
   }
   settings.additional_input=await dialog.locator('input,select').evaluateAll(ns=>ns.map(n=>({type:n.type,value:n.value,checked:n.checked})));
   await p.keyboard.press('Escape');await sleep(200);
  }
  await input.fill(j.prompt);
  const send=p.getByRole('button',{name:'Send message',exact:true});
  await send.waitFor({state:'visible',timeout:10000});
  const request={...j,interface:'poe-browser',selected_model:name,official_bot_author:author,
   settings,requested_reasoning_effort:'low',requested_at:now()};
  save(loc('requests',j.id),request);submitted=true;
  await send.click();console.log('Submitted',j.id);
  const started=Date.now();let text='',last='',stable=Date.now(),provider_error=null,finished=false;
  while(Date.now()-started<180000){
   const current=await p.locator('body').innerText();
   if(/not enough points|insufficient points|requires more points|needs more points|do not have enough points|out of points/i.test(current)){provider_error='Poe existing free points insufficient for this bot';break;}
   const roots=p.locator('[class*="ChatMessage_chatMessage__"]').filter({has:p.locator('[class*="BotMessageHeader_wrapper__"]')});
   if(await roots.count()){
    const root=roots.last();if(!(await root.locator('[class*="BotMessageHeader_wrapper__"]').innerText()).includes(name))throw Error('Returned bot header differs');
    text=(await root.locator('[class*="Markdown_markdownContainer"] p').allInnerTexts()).join('\n\n').trim();
    if(text!==last){last=text;stable=Date.now();}
    const stop=p.getByRole('button',{name:/^Stop/});
    if(text&&Date.now()-stable>=8000&&(!(await stop.count())||!(await stop.first().isVisible()))){finished=true;break;}
   }
   await sleep(1500);
  }
  if(!finished&&!provider_error)throw Error('Outcome uncertain; inspect existing Poe conversation, do not resend');
  if(finished){const users=await p.locator('[class*="Message_rightSideMessageBubble"]').allInnerTexts();if(users.length!==1||!users[0].includes(j.prompt))throw Error('User prompt/history mismatch');}
  const seen=new Set();
  for(const dir of fs.readdirSync(path.join(ROOT,'data/augmentation')))if(dir.startsWith('pilot_'))for(const row of readSamples(path.join(ROOT,'data/augmentation',dir)))seen.add(hash(row.text));
  for(const file of ['data/train.csv','data/test.csv'])for(const row of parseCSV(fs.readFileSync(path.join(ROOT,file),'utf8')))seen.add(hash(row.text));
  const reasons=provider_error?[provider_error]:problems(text,seen);
  const r={...request,text,text_sha256:hash(text),word_count:text?text.split(/\s+/u).length:0,
   observed_reasoning_effort:settings.observed_reasoning_effort,
   label_status:'experimental_platform_selected_bot',source_label_status:'experimental_platform_selected_bot',
   disposition:reasons.length?'rejected':'accepted',reasons,provider_error,backend_completion_unknown:false,
   conversation_url:p.url(),generated_at:now(),identity_limitation:'Exact official provider bot in Poe; underlying served model version is not independently verified.'};
  save(loc('raw',j.id),r);save(loc('responses',j.id),r);console.log(r.disposition,j.id,r.word_count,reasons);
  if(provider_error)save(loc('blocked',j.model),{reason:provider_error,failed_id:j.id,updated_utc:now()});
  await exportRows();return !provider_error;
 }catch(e){
  save(loc('blocked',j.model),{reason:e.message,submitted,pending_id:submitted&&!fs.existsSync(loc('responses',j.id))?j.id:null,
   backend_completion_unknown:submitted&&!fs.existsSync(loc('responses',j.id)),conversation_url:p.url(),updated_utc:now()});
  console.error('Stopped',j.model,e.message);await exportRows();return false;
 }
}
async function main(){
 const plan=JSON.parse(fs.readFileSync(path.join(OUT,'plan.json')));
 const models=process.argv.slice(2).length?process.argv.slice(2):Object.keys(BOTS);
 if(models.some(m=>!BOTS[m]))throw Error('Invalid exact Poe model');
 const lock=path.join(OUT,'.poe.'+models.join('_')+'.runner.lock');fs.writeFileSync(lock,String(process.pid),{flag:'wx'});
 let b;
 try{
  b=await chromium.connectOverCDP('http://127.0.0.1:9227',{timeout:15000});const p=await b.contexts()[0].newPage();p.setDefaultTimeout(10000);
  const queues=new Map();
  for(const model of models){
   if(fs.existsSync(loc('blocked',model)))continue;
   const jobs=plan.jobs.filter(j=>j.model===model);
   if(jobs.some(j=>fs.existsSync(loc('requests',j.id))&&!fs.existsSync(loc('responses',j.id))))throw Error('Pending Poe calls require inspection: '+model);
   queues.set(model,jobs.filter(j=>!fs.existsSync(loc('responses',j.id))&&!priorOutcome(j)));
  }
  while(queues.size){for(const [model,jobs] of [...queues]){
   if(!jobs.length){queues.delete(model);continue;}
   const j=jobs.shift();if(priorOutcome(j))continue;
   if(!await collect(p,j))queues.delete(model);
   await sleep(1500);
  }}
 }finally{if(b)await b.close();fs.unlinkSync(lock);}
}
if(require.main===module)main().catch(e=>{console.error(e.stack);process.exitCode=1});
