// Shared browser augmentation runner. No private endpoints or credential extraction.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const ROOT = path.resolve(__dirname, '..');
const {copyAistudioMarkdown} = require('./aistudio_response_source.cjs');
const MODELS = {
 'gemini-3.1-pro-preview': {site:'aistudio',label:'gemini-3.1-pro-preview'},
 'gemini-3.6-flash': {site:'aistudio',label:'gemini-3.6-flash'},
 'gemini-3.8-flash': {site:'aistudio',label:'gemini-3.8-flash'},
 'qwen3.8-max': {site:'qwen',label:'Qwen3.8-Max'},
 'glm-5.3': {site:'zai',label:'GLM-5.3'},
 'glm-5.3-flash': {site:'zai',label:'GLM-5.3-Flash'},
};
const STATUS = 'experimental_ui_selected_model';
const sleep = ms => new Promise(r=>setTimeout(r,ms));
const hash = text => crypto.createHash('sha256').update(text).digest('hex');
const textHash = text => hash(text.replace(/\s+/gu,' ').trim().toLowerCase());
function parseCSV(text) {
 const rows=[];let row=[],cell='',quoted=false;
 for(let i=0;i<text.length;i++){
  const c=text[i];
  if(c==='"'){if(quoted && text[i+1]==='"'){cell+='"';i++;}else quoted=!quoted;}
  else if(!quoted && (c===',' || c==='\n')){row.push(cell);cell='';if(c==='\n'){rows.push(row);row=[];}}
  else if(c!=='\r' || quoted)cell+=c;
 }
 if(quoted)throw Error('Unterminated CSV field');
 if(cell || row.length){row.push(cell);rows.push(row);}
 const header=rows.shift();if(!header)throw Error('Empty CSV');
 if(new Set(header).size!==header.length)throw Error('Duplicate CSV headers');
 return rows.filter(r=>r.some(Boolean)).map(r=>{
  if(r.length!==header.length)throw Error('CSV row width mismatch');
  return Object.fromEntries(header.map((h,i)=>[h,r[i]]));
 });
}
const csvCell = value => '"'+String(value??'').replaceAll('"','""')+'"';
function writeJSON(file,data){fs.writeFileSync(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'});}
function options(argv) {
 const o={models:Object.keys(MODELS),limit:1,out:path.join(ROOT,'data/generated/browser_v003'),run:false,status:false};
 for(let i=0;i<argv.length;i++){
  const arg=argv[i];
  if(arg==='--run')o.run=true;
  else if(arg==='--status')o.status=true;
  else if(['--models','--limit','--out','--capture-pending'].includes(arg)){
   const value=argv[++i];if(!value || value.startsWith('--'))throw Error('Missing value for '+arg);
   if(arg==='--models')o.models=value.split(',');
   if(arg==='--limit')o.limit=Number(value);
   if(arg==='--out')o.out=path.resolve(value);
   if(arg==='--capture-pending')o.capture=value;
  }else throw Error('Unknown option '+arg);
 }
 if(!Number.isInteger(o.limit)||o.limit<1||o.limit>50)throw Error('--limit must be between 1 and 50 prompts per model');
 if(!o.models.length || new Set(o.models).size!==o.models.length || o.models.some(m=>!MODELS[m]))
  throw Error('Choose unique exact model IDs: '+Object.keys(MODELS).join(','));
 if([o.run,o.status,Boolean(o.capture)].filter(Boolean).length>1)throw Error('Choose --run, --status or --capture-pending');
 return o;
}
function makePlan(o) {
 const promptFile=path.join(ROOT,'data/augmentation/prompts_v2.csv');
 const prompts=parseCSV(fs.readFileSync(promptFile,'utf8')).slice(0,o.limit);
 if(prompts.length!==o.limit || new Set(prompts.map(p=>p.prompt_id)).size!==prompts.length)
  throw Error('Invalid shared prompt plan');
 const jobs=prompts.flatMap(p=>o.models.map(model=>({
  id:model+'__'+p.prompt_id,model,prompt_id:p.prompt_id,prompt:p.prompt,target_words:Number(p.target_words),
 })));
 return {schema_version:1,batch_id:path.basename(o.out),models:o.models,jobs,
  prompt_file:path.relative(ROOT,promptFile),prompt_file_sha256:hash(fs.readFileSync(promptFile)),
  label_status:STATUS,identity_limitation:'Visible model selector only; no independent server model metadata.'};
}
function paths(out,id){return {request:path.join(out,'requests',id+'.json'),response:path.join(out,'responses',id+'.json')};}
function checkRecord(r,j) {
 if(r.id!==j.id||r.model!==j.model||r.prompt_id!==j.prompt_id||r.prompt!==j.prompt||
    r.label_status!==STATUS||typeof r.text!=='string'||r.text_sha256!==textHash(r.text)||
    !['accepted','rejected'].includes(r.disposition)||r.selected_model!==MODELS[j.model].label)
  throw Error('Invalid saved response: '+j.id);
}
function pending(out,plan) {
 return plan.jobs.filter(j=>{const p=paths(out,j.id);return fs.existsSync(p.request)&&!fs.existsSync(p.response);});
}
function knownHashes(out) {
 const seen=new Set();
 const files=[path.join(ROOT,'data/train.csv'),path.join(ROOT,'data/test.csv')];
 for(const dir of fs.readdirSync(path.join(ROOT,'data/generated'),{withFileTypes:true})){
  if(dir.isDirectory() && path.resolve(ROOT,'data/generated',dir.name)!==path.resolve(out))
   files.push(path.join(ROOT,'data/generated',dir.name,'train.csv'));
 }
 files.push(path.join(ROOT,'data/augmentation/train_extra_astra_experimental.csv'));
 for(const file of files)if(fs.existsSync(file))for(const r of parseCSV(fs.readFileSync(file,'utf8')))seen.add(textHash(r.text));
 return seen;
}
function problems(text,seen) {
 const reasons=[],n=text.trim()?text.trim().split(/\s+/u).length:0;
 if(n<40||n>250)reasons.push('word_count_outside_40_250');
 if(/[\r\n]/u.test(text.trim()))reasons.push('not_single_paragraph');
 if(seen.has(textHash(text)))reasons.push('duplicate_text');
 if(/^\s*(#|[-*]\s|\d+[.)]\s)/u.test(text))reasons.push('heading_or_list');
 return reasons;
}
function summarize(out,plan,exportCSV=false) {
 const accepted=[],rejected=[],seen=new Set();
 for(const j of plan.jobs){
  const file=paths(out,j.id).response;if(!fs.existsSync(file))continue;
  const r=JSON.parse(fs.readFileSync(file));checkRecord(r,j);
  if(r.disposition==='accepted'){
   if(seen.has(r.text_sha256))throw Error('Duplicate accepted response');
   seen.add(r.text_sha256);accepted.push(r);
  }else rejected.push(r);
 }
 const complete=plan.jobs.filter(j=>plan.models.every(m=>accepted.some(r=>r.prompt_id===j.prompt_id&&r.model===m)));
 const completePrompts=new Set(complete.map(j=>j.prompt_id));
 const eligible=accepted.filter(r=>completePrompts.has(r.prompt_id));
 const summary={batch_id:plan.batch_id,planned:plan.jobs.length,accepted:accepted.length,rejected:rejected.length,
  pending:pending(out,plan).map(j=>j.id),complete_prompts:completePrompts.size,exported_rows:eligible.length,
  models:plan.models,label_status:STATUS,training_integration:'Separate experimental batch; export contains only shared prompt cells completed by every selected model.'};
 if(exportCSV){
  const columns=['id','prompt_id','text','model','label_status'];
  const csv=[columns.join(','),...eligible.map(r=>columns.map(c=>csvCell(c==='id'?plan.batch_id+'_'+r.id:r[c])).join(','))].join('\n')+'\n';
  fs.writeFileSync(path.join(out,'train.csv'),csv);
  fs.writeFileSync(path.join(out,'manifest.json'),JSON.stringify(summary,null,2)+'\n');
 }
 return summary;
}
async function dismiss(p) {
 const cookie=p.getByRole('button',{name:'Entendido',exact:true});if(await cookie.isVisible())await cookie.click();
 const drive=p.getByRole('heading',{name:'Save your conversations in Google Drive (Recommended)',exact:true});
 if(await drive.isVisible())await p.getByRole('button',{name:'Cancel',exact:true}).click();
}
// Read the final response blocks without the separate reasoning UI.
function zaiFinalText(root) {
 return Array.from(root.childNodes).map(node=>{
  if(node.nodeType===3)return node.textContent.trim();
  if(node.nodeType!==1||node.matches('.thinking-chain-container'))return '';
  return node.innerText.trim();
 }).filter(Boolean).join('\n\n');
}
function adapter(p,model) {
 let captureEvidence = null;
 const cfg=MODELS[model],site=cfg.site;
 const response=site==='aistudio'?'ms-chat-turn:not(.thought-activity-host) .chat-turn-container.model ms-prompt-chunk':
  site==='qwen'?'.response-message-content.phase-answer':'main .chat-assistant #response-content-container > .markdown-prose';
 const input=()=>site==='qwen'
  ?p.getByRole('textbox',{name:'How can I help you today?',exact:true}).or(p.getByPlaceholder('Ask Qwen',{exact:true})).first()
  :p.getByRole('textbox',{name:site==='aistudio'?'Enter a prompt':'Send a Message',exact:true});
 async function verify(){
  let selected;
  if(site==='aistudio'){
   const escaped=model.replaceAll('.','\\.');
   const marker=p.getByRole('button',{name:new RegExp('^Gemini .* '+escaped+' ')});
   await marker.waitFor({timeout:20000});selected=await marker.innerText();
   if(!selected.includes(model))throw Error('Exact Gemini model unavailable');
  }else{
   selected=(await p.getByRole('button',{name:site==='qwen'?'Select Model':'Select a model',exact:true}).innerText()).trim();
   if(selected!==cfg.label)throw Error('Model selection mismatch: '+selected+'; requested '+cfg.label);
  }
  return cfg.label;
 }
 async function prepare(){
  if(site==='aistudio'){
   await p.goto('https://aistudio.google.com/prompts/new_chat?model='+model,{waitUntil:'domcontentloaded'});
   // Restoring the authenticated browser can delay AI Studio's editor mount.
   // This wait is preflight only: no prompt has been submitted yet.
   await input().waitFor({timeout:90000});await dismiss(p);await verify();
   await p.getByRole('button',{name:'No API key selected',exact:true}).waitFor({timeout:5000});
   for(const name of ['Structured outputs','Code execution','Function calling','Grounding with Google Search','Grounding with Google Maps','Browse the url context']){
    const sw=p.getByRole('switch',{name,exact:true});
    if(await sw.getAttribute('aria-checked')==='true')await sw.click();
    if(await sw.getAttribute('aria-checked')!=='false')throw Error('Tool was not disabled: '+name);
   }
   const temp=p.getByRole('spinbutton',{name:'Temperature',exact:true});let temperature=null;
   if(await temp.count()){await temp.fill('1');await temp.press('Tab');temperature=await temp.inputValue();if(Number(temperature)!==1)throw Error('Temperature mismatch');}
   const thinking=(await p.getByRole('combobox',{name:'Thinking Level',exact:true}).innerText()).trim();
   if(await p.locator('ms-chat-turn').count())throw Error('Expected empty AI Studio chat');
   return {temperature,thinking_level:thinking,tools:false,api_key_selected:false};
  }
  await p.goto(site==='qwen'?'https://chat.qwen.ai/':'https://chat.z.ai/',{waitUntil:'domcontentloaded'});
  await input().waitFor({timeout:30000});
  const selector=p.getByRole('button',{name:site==='qwen'?'Select Model':'Select a model',exact:true});
  if((await selector.innerText()).trim()!==cfg.label){
   await selector.click();
   if(site==='qwen'){
    const option=p.getByRole('option',{name:'Qwen3.8-Max The flagship of Qwen3.8 model delivering state-of-the-art performance.',exact:true});
    if(await option.isVisible())await option.click();
    else await p.getByText(cfg.label,{exact:true}).click();
   }
   else await p.getByRole('button',{name:'model-item',exact:true}).filter({hasText:new RegExp('^\\s*'+cfg.label.replaceAll('.','\\.')+'\\s*$')}).click();
   await p.keyboard.press('Escape');
  }
  if(site==='qwen')await p.keyboard.press('Escape');
  await verify();
  if(await p.locator(response).count())throw Error('Expected an empty chat');
  let mode=null;
  if(site==='qwen'){
   mode=(await p.getByRole('button',{name:'Select Mode',exact:true}).innerText()).trim();
   if(!mode)mode=(await p.locator('.qwen-chat-v2-dropdown-menu-select-label').first().innerText()).trim();
  }
  return {parameters:'Web defaults; temperature and seed not controlled',mode};
 }
 async function wait(){
  const start=Date.now();let last='',stable=Date.now(),next=15000;
  while(Date.now()-start<240000){
   if(site==='aistudio'){
    await dismiss(p);
    const error=p.locator('.model-error');
    if(await error.count()){
     const message=(await error.allInnerTexts()).join(' ').replace(/\s+/gu,' ').trim();
     const failure=Error(message);failure.provider_error=message;throw failure;
    }
   }
   if(['qwen','zai'].includes(site)&&await p.locator('#aliyunCaptcha-mask').isVisible()){
    const failure=Error('Manual verification is required; preserve the pending request without resending.');failure.verification_required=true;throw failure;
   }
   if(site==='qwen'&&await p.locator('iframe#baxia-dialog-content').isVisible()){
    const failure=Error('Qwen requires manual slider verification; preserve the pending request without resending.');failure.verification_required=true;throw failure;
   }
   if(site==='zai'){
    const errors=p.locator('main .chat-assistant [class*="border-red-"]');
    if(await errors.count()){
     const message=(await errors.allInnerTexts()).join(' ').replace(/\s+/gu,' ').trim();
     const failure=Error(message);failure.provider_error=message;throw failure;
    }
   }
   if(site==='qwen'&&await p.getByText("You've reached today's Qwen3.8-Max limit. Upgrade your membership or switch to another model above to continue.",{exact:true}).isVisible()){
    const failure=Error('Qwen3.8-Max daily free limit reached');failure.provider_error='qwen_daily_model_limit';throw failure;
   }
   const nodes=p.locator(response);
   // The newer Qwen UI mounts only one candidate and exposes the others via 1/N.
   const alternateQwen=site==='qwen'&&(await p.locator('.qwen-chat-ui-packages-siblings-text').allInnerTexts())
    .some(t=>{const m=t.trim().match(/^\d+\s*\/\s*(\d+)$/u);return m&&Number(m[1])>1;});
   if(site==='qwen'&&(await nodes.count()>1||alternateQwen)&&!(await p.getByRole('button',{name:'Stop',exact:true}).isVisible())){
    const failure=Error('Qwen returned multiple response candidates for one prompt; quarantine without choosing a model.');failure.provider_error='ambiguous_multiple_response_candidates';failure.raw_candidates=await nodes.allInnerTexts();throw failure;
   }
   const text=site==='zai'?(await nodes.count()===1?await nodes.evaluate(zaiFinalText):''):(await nodes.allInnerTexts()).join('\n\n').trim();
   if(text!==last){last=text;stable=Date.now();}
   let done;
   if(site==='zai')done=await p.locator('.copy-response-button').isVisible()&&await p.locator('.regenerate-response-button').isVisible()&&await p.locator('#send-message-button').isDisabled();
   else done=!(await p.getByRole('button',{name:'Stop',exact:true}).isVisible())&&await p.getByRole('button',{name:site==='qwen'?'Copy':'Good response',exact:true}).isVisible();
   if(text&&done&&Date.now()-stable>=6000){
    if(await nodes.count()!==1)throw Error('Unexpected multiple model responses');
    if(site==='aistudio' && await nodes.locator('ms-katex, .katex, math').count()) {
     const copied = await copyAistudioMarkdown(p);
     captureEvidence = copied.evidence;
     return copied.text;
    }
    return text;
   }
   if(Date.now()-start>=next){console.log('Waiting '+model+' '+Math.round((Date.now()-start)/1000)+'s');next+=15000;}
   await sleep(2000);
  }
  throw Error('Timed out; request remains pending. Inspect the browser before any retry.');
 }
 async function verifyPrompt(prompt){
  if(site==='zai'){
   if(!(await p.locator('main').innerText()).includes(prompt))throw Error('Prompt not found in chat');
   if(await p.locator('.copy-response-button').count()!==1)throw Error('Unexpected chat history');
  }else{
   const users=p.locator(site==='qwen'?'.chat-user-message':'ms-chat-turn .chat-turn-container.user ms-prompt-chunk');
   const texts=await users.allInnerTexts();
   if(texts.length!==1||texts[0].trim()!==prompt)throw Error('Unexpected user prompt/history');
  }
 }
 return {prepare,verify,verifyPrompt,input,wait,captureEvidence:()=>captureEvidence,send:async()=>{
  if(site==='zai')await input().press('Enter');
  else await p.getByRole('button',{name:site==='qwen'?'Send':'Run',exact:true}).click();
 }};
}
async function run(o,plan){
 fs.mkdirSync(o.out,{recursive:true});
 const lock=path.join(o.out,'.runner.lock');
 const handle=fs.openSync(lock,'wx');fs.writeFileSync(handle,JSON.stringify({pid:process.pid,started_at:new Date().toISOString()}));fs.closeSync(handle);
 let browser;
 try{
  const planFile=path.join(o.out,'plan.json');
  if(fs.existsSync(planFile)){
   if(JSON.stringify(JSON.parse(fs.readFileSync(planFile)))!==JSON.stringify(plan))throw Error('Plan differs; use a new --out or the original options.');
  }else writeJSON(planFile,plan);
  for(const dir of ['requests','responses','raw'])fs.mkdirSync(path.join(o.out,dir),{recursive:true});
  const state=summarize(o.out,plan);
  if(o.capture){if(!state.pending.includes(o.capture))throw Error('Requested ID is not pending: '+o.capture);}
  else if(state.pending.length)throw Error('Pending requests require inspection: '+state.pending.join(', '));
  const seen=knownHashes(o.out);
  for(const j of plan.jobs){const file=paths(o.out,j.id).response;if(fs.existsSync(file)){const r=JSON.parse(fs.readFileSync(file));seen.add(r.text_sha256);}}
  const jobs=plan.jobs.filter(j=>o.capture?j.id===o.capture:!fs.existsSync(paths(o.out,j.id).response));
  if(!jobs.length){console.log('All planned jobs already have outcomes.');return;}
  const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');
  browser=await chromium.connectOverCDP(process.env.BROWSER_CDP_URL||'http://127.0.0.1:9227',{timeout:10000});
  const context=browser.contexts()[0],pages=new Map();
  for(const j of jobs){
   const site=MODELS[j.model].site;
   let page,a,settings,selected,requested_at;const files=paths(o.out,j.id);
   if(o.capture){
    const request=JSON.parse(fs.readFileSync(files.request));
    if(request.id!==j.id||request.model!==j.model||request.prompt!==j.prompt||request.selected_model!==MODELS[j.model].label)
     throw Error('Pending request differs from the plan');
    const matches=[];
    for(const candidate of context.pages()){
     const host=new URL(candidate.url()).hostname;
     if(host!==(site==='aistudio'?'aistudio.google.com':site==='qwen'?'chat.qwen.ai':'chat.z.ai'))continue;
     candidate.setDefaultTimeout(2000);const check=adapter(candidate,j.model);
     try{await check.verifyPrompt(j.prompt);await check.verify();matches.push(candidate);}catch{}
    }
    if(matches.length!==1)throw Error('Expected exactly one open conversation matching the pending prompt and model; found '+matches.length);
    page=matches[0];a=adapter(page,j.model);
    ({settings,requested_at}=request);selected=await a.verify();
    console.log('Capturing existing request '+j.id+' without sending');
   }else{
    if(!pages.has(site))pages.set(site,await context.newPage());
    page=pages.get(site);page.setDefaultTimeout(15000);
    a=adapter(page,j.model);settings=await a.prepare();
    await a.input().fill(j.prompt);
    selected=await a.verify();requested_at=new Date().toISOString();
    writeJSON(files.request,{...j,settings,selected_model:selected,label_status:STATUS,requested_at,runner_sha256:hash(fs.readFileSync(__filename))});
    await a.send();console.log('Submitted '+j.id);
   }
   let text='',providerError=null;
   try{text=await a.wait();}catch(error){if(!error.provider_error)throw error;providerError=error.provider_error;}
   const rawPath=path.join(o.out,'raw',j.id+'.json');
   if(fs.existsSync(rawPath)){
    const raw=JSON.parse(fs.readFileSync(rawPath));
    if(raw.id!==j.id||raw.prompt!==j.prompt||raw.text!==text)throw Error('Existing raw capture differs; inspect before recovery');
   }else writeJSON(rawPath,{...j,text,provider_error:providerError,settings,requested_at,captured_at:new Date().toISOString(),conversation_url:page.url()});
   await a.verify();await a.verifyPrompt(j.prompt);
   const reasons=providerError?['provider_error: '+providerError]:problems(text,seen);
   const r={...j,text,word_count:text?text.split(/\s+/u).length:0,text_sha256:textHash(text),selected_model:selected,
    settings,label_status:STATUS,identity_limitation:plan.identity_limitation,interface:site+'-browser',
    requested_at,generated_at:new Date().toISOString(),conversation_url:page.url(),
    disposition:reasons.length?'rejected':'accepted',reasons,provider_error:providerError};
   writeJSON(files.response,r);seen.add(r.text_sha256);
   console.log(r.disposition+' '+j.id+': '+r.word_count+' words'+(reasons.length?' ('+reasons.join(', ')+')':''));
   summarize(o.out,plan,true);await sleep(3000);
  }
 }finally{
  try{if(fs.existsSync(path.join(o.out,'plan.json')))console.log(JSON.stringify(summarize(o.out,JSON.parse(fs.readFileSync(path.join(o.out,'plan.json'))),true),null,2));}
  finally{try{if(browser)await browser.close();}finally{fs.unlinkSync(lock);}}
 }
}
async function main(argv=process.argv.slice(2)){
 const o=options(argv);
 if(o.status){const plan=JSON.parse(fs.readFileSync(path.join(o.out,'plan.json')));console.log(JSON.stringify(summarize(o.out,plan),null,2));return;}
 const plan=o.capture?JSON.parse(fs.readFileSync(path.join(o.out,'plan.json'))):makePlan(o);
 if(!o.run&&!o.capture){console.log(JSON.stringify({mode:'dry_run',output:o.out,models:plan.models,prompts_per_model:o.limit,total_requests:plan.jobs.length,first_prompt:plan.jobs[0].prompt,label_status:STATUS},null,2));return;}
 await run(o,plan);
}
module.exports={MODELS,STATUS,parseCSV,options,makePlan,paths,pending,checkRecord,problems,summarize,textHash,zaiFinalText,adapter,run};
if(require.main===module)main().catch(e=>{console.error(e.message);process.exitCode=1;});
