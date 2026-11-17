// Collect public UI completions into the isolated, predeclared competition-topic plan.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const {MODELS,adapter,problems,parseCSV}=require('./generate_browser_batch.cjs');
const ROOT=path.resolve(__dirname,'..'), OUT=path.join(ROOT,'data/augmentation/pilot_v004');
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const digest=t=>crypto.createHash('sha256').update(t.replace(/\s+/gu,' ').trim().toLowerCase()).digest('hex');
function save(file,r){const tmp=file+'.'+process.pid+'.tmp';fs.writeFileSync(tmp,JSON.stringify(r,null,2)+'\n');fs.renameSync(tmp,file);}
const locations=j=>Object.fromEntries(['requests','responses','raw'].map(d=>[d,path.join(OUT,d,j.id+'.json')]));
function known(){const hashes=new Set();let files=['data/train.csv','data/test.csv','data/augmentation/train_extra_astra_experimental.csv'];for(const d of fs.readdirSync(path.join(ROOT,'data/generated')))files.push('data/generated/'+d+'/train.csv');for(const d of fs.readdirSync(path.join(ROOT,'data/augmentation')))if(d.startsWith('pilot_'))files.push('data/augmentation/'+d+'/samples.csv');for(const f of files)if(fs.existsSync(path.join(ROOT,f)))for(const r of parseCSV(fs.readFileSync(path.join(ROOT,f),'utf8')))hashes.add(digest(r.text));for(const f of fs.readdirSync(path.join(OUT,'responses')).filter(f=>f.endsWith('.json'))){const r=JSON.parse(fs.readFileSync(path.join(OUT,'responses',f)));if(r.disposition==='accepted')hashes.add(digest(r.text));}return hashes;}
const GSPARK_LABELS={'gemini-3.7-flash':'Gemini 3.7 Flash','kimi-k3':'Kimi K3','glm-5.3':'GLM-5.3'};
function canRetryConfirmedFailure(r,{capacity=false,quota=false}={}){
 if(r.disposition!=='rejected'||r.backend_completion_unknown===true)return false;
 const error=r.provider_error||'', text=r.text||'';
 return (capacity&&!text.trim()&&/capacity|Too many people/i.test(error))||
  (quota&&(/qwen_daily_model_limit|genspark.*quota|Genspark free quota/i.test(error)||/used all your credits/i.test(text)));
}
function genspark(p,model='gemini-3.7-flash'){
 let captureEvidence=null;
 const {copyGensparkMarkdown}=require('./genspark_response_source.cjs');
 const label=GSPARK_LABELS[model];if(!label)throw Error('Unsupported Genspark model');
 const input=()=>p.getByRole('textbox',{name:'Ask anything, create anything',exact:true});
 const selector=()=>p.locator('.model-selection-button');
 async function verify(){if((await selector().innerText()).trim()!==label)throw Error('Genspark exact model unavailable: '+label);return label;}
 return {input,verify,captureEvidence:()=>captureEvidence,verifyPrompt:async prompt=>{if(!(await p.locator('body').innerText()).includes(prompt))throw Error('Prompt missing');if(await p.locator('.answer-markdown').count()!==1)throw Error('Unexpected response count');},
 prepare:async()=>{await p.goto('https://www.genspark.ai/agents?type=ai_chat',{waitUntil:'domcontentloaded'});await input().waitFor({timeout:30000});await selector().click();const dialog=p.getByRole('dialog');const search=p.getByRole('switch',{name:'Search Web',exact:true});if(await search.getAttribute('aria-checked')==='true')await search.click();if(await search.getAttribute('aria-checked')!=='false')throw Error('Web search was not disabled');await dialog.getByText(label,{exact:true}).click();await input().click();await verify();if(await p.locator('.answer-markdown').count())throw Error('Expected fresh Genspark chat');return {search_web:false,account_plan:'free',temperature:'UI default'};},
 send:async()=>{await p.getByRole('button',{name:'Send message',exact:true}).click();},
 wait:async()=>{let last='',stable=Date.now();const start=Date.now();while(Date.now()-start<240000){const body=await p.locator('body').innerText();if(/not enough credits|insufficient credits|daily limit|out of credits|used all your credits/i.test(body)){const e=Error('Genspark free quota unavailable');e.provider_error=e.message;e.quota_exhausted=true;throw e;}const text=(await p.locator('.answer-markdown').allInnerTexts()).join('\n\n').trim();if(text!==last){last=text;stable=Date.now();}if(text&&/Response finished\./.test(body)&&Date.now()-stable>=4000){const copied=await copyGensparkMarkdown(p);captureEvidence=copied.evidence;return copied.text;}await sleep(1500);}throw Error('Genspark response uncertain; inspect pending request');}
 };
}
function kimi(p){
 const input=()=>p.getByRole('textbox');
 async function verify(){const current=(await p.locator('.current-model').innerText()).trim();if(!/^K3\s+(High|Standard)$/.test(current))throw Error('Expected exact K3; got '+current);return current.replace(/\s+/g,' ');}
 return {input,verify,verifyPrompt:async prompt=>{if(!(await p.locator('body').innerText()).includes(prompt))throw Error('Kimi prompt missing');},
 prepare:async()=>{await p.goto('https://www.kimi.ai/',{waitUntil:'domcontentloaded'});await input().waitFor({timeout:30000});const got=p.getByText('Got it',{exact:true});if(await got.isVisible())await got.click();if(!/^K3\s+(High|Standard)$/.test((await p.locator('.current-model').innerText()).trim())){await p.locator('.current-model').click();await p.getByText('More models',{exact:true}).hover();await p.getByText('K3',{exact:true}).click();}await verify();if((await p.locator('.current-model').innerText()).includes('High')){await p.locator('.current-model').click();await p.locator('[data-testid="model-effort-item"]').hover();await p.locator('.effort-name').filter({hasText:/^Standard$/}).click();await input().click();}await verify();if((await p.locator('.message-list').innerText()).trim())throw Error('Expected empty Kimi conversation');return {thinking_level:(await p.locator('.current-model').innerText()).includes('Standard')?'Standard':'High',account_plan:'existing'};},
 send:async()=>{await p.locator('.send-button-container').click();},
 wait:async()=>{const start=Date.now();let last='',stable=Date.now();while(Date.now()-start<240000){const modal=p.locator('.modal-container');if(await modal.isVisible()){const message=await modal.innerText();if(/Too many people|subscription.*priority/i.test(message)){const e=Error(message);e.provider_error=message;throw e;}}const nodes=p.locator('.message-content .markdown');const text=(await nodes.allInnerTexts()).join('\n\n').trim();if(text!==last){last=text;stable=Date.now();}if(text&&Date.now()-stable>10000&&!(await p.locator('[class*="stop-button"]').isVisible()))return text;await sleep(2000);}throw Error('Kimi uncertain; inspect pending request');}
 };
}
function configuredAdapter(p,model){
 const a=adapter(p,model), prepare=a.prepare;
 if(MODELS[model].site==='aistudio')a.prepare=async()=>{
  const settings=await prepare();const thinking=p.getByRole('combobox',{name:'Thinking Level',exact:true});
  if((await thinking.innerText()).trim()!=='Low'){await thinking.click();const low=p.getByRole('option',{name:'Low',exact:true});
  if(await low.isVisible())await low.press('Enter');else await p.keyboard.press('Escape');}
  settings.thinking_level=(await thinking.innerText()).trim();return settings;
 };
 return a;
}
async function main(){
 const plan=JSON.parse(fs.readFileSync(path.join(OUT,'plan.json'))), argv=process.argv.slice(2);
 const afterIndex=argv.indexOf('--after-prompt'), after=afterIndex>=0?Number(argv[afterIndex+1]):0;
 if(afterIndex>=0)argv.splice(afterIndex,2);
 const retryIndex=argv.indexOf('--retry-capacity'), retryCapacity=retryIndex>=0;if(retryCapacity)argv.splice(retryIndex,1);
 const serialIndex=argv.indexOf('--serial');const serial=serialIndex>=0;if(serial)argv.splice(serialIndex,1);
 const routeIndex=argv.indexOf('--route'), route=routeIndex>=0?argv[routeIndex+1]:null;if(routeIndex>=0)argv.splice(routeIndex,2);if(route&&route!=='genspark')throw Error('Unsupported route');
 const goalIndex=argv.indexOf('--goal'), goal=goalIndex>=0?Number(argv[goalIndex+1]):Infinity;if(goalIndex>=0)argv.splice(goalIndex,2);if(goalIndex>=0&&(!Number.isInteger(goal)||goal<1||goal>plan.target_per_class))throw Error('Invalid class goal');
 const maxIndex=argv.indexOf('--max-new'), maxNew=maxIndex>=0?Number(argv[maxIndex+1]):Infinity;if(maxIndex>=0)argv.splice(maxIndex,2);if(maxIndex>=0&&(!Number.isInteger(maxNew)||maxNew<1||maxNew>56))throw Error('Invalid new-request limit');
 const quotaIndex=argv.indexOf('--retry-quota'),retryQuota=quotaIndex>=0;if(retryQuota)argv.splice(quotaIndex,1);
 const selected=argv;
 const models=selected.length?selected:[...Object.keys(MODELS),'gemini-3.7-flash','kimi-k3'];
 if(route==='genspark'){const allowed=JSON.parse(fs.readFileSync(path.join(ROOT,'config/augmentation_routes.json'))).genspark.allowed_models;if(models.some(m=>!allowed.includes(m)))throw Error('Genspark route not authorized by the saved user preference');}
 if(models.some(m=>!plan.classes.includes(m)||(!MODELS[m]&&!['gemini-3.7-flash','kimi-k3'].includes(m))))throw Error('Unsupported browser model');
 const jobs=plan.jobs.filter(j=>models.includes(j.model)&&Number(j.prompt_id.split('_').at(-1))>after);
 for(const j of jobs){const f=locations(j);if(fs.existsSync(f.requests)&&!fs.existsSync(f.responses))throw Error('Pending request requires inspection: '+j.id);}
 if(retryCapacity||retryQuota)for(const j of jobs){const f=locations(j);if(!fs.existsSync(f.responses))continue;const r=JSON.parse(fs.readFileSync(f.responses));if(!canRetryConfirmedFailure(r,{capacity:retryCapacity,quota:retryQuota}))continue;const base=path.join(OUT,'attempt_history',j.id);fs.mkdirSync(base,{recursive:true});const attempt=String(fs.readdirSync(base).length+1).padStart(3,'0');const dir=path.join(base,attempt);fs.mkdirSync(dir);for(const [kind,file] of Object.entries(f))if(fs.existsSync(file))fs.renameSync(file,path.join(dir,kind+'.json'));console.log('Retry allowed after confirmed service failure: '+j.id);}
 const scope=selected.length?'_'+models.join('_')+(after?'_after'+after:'')+(route?'_'+route:''):'';
 const lock=path.join(OUT,'.browser'+scope+'.lock');fs.writeFileSync(lock,String(process.pid),{flag:'wx'});
 const {chromium}=require('/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');let b,gensparkQuotaExhausted=false;
 try{b=await chromium.connectOverCDP('http://127.0.0.1:9227',{timeout:20000});const context=b.contexts()[0];
 const groups=new Map();for(const model of models){const site=serial?'serial':model; if(!groups.has(site))groups.set(site,[]);groups.get(site).push(model);}
 await Promise.all([...groups.values()].map(async group=>{for(const model of group){if(gensparkQuotaExhausted&&(route==='genspark'||model==='gemini-3.7-flash'))break;const page=await context.newPage();page.setDefaultTimeout(15000);let blocked=false,consecutiveCapacity=0,newSubmissions=0;
 for(const j of jobs.filter(j=>j.model===model)){
 const f=locations(j);if(fs.existsSync(f.responses))continue;if(blocked||newSubmissions>=maxNew)break;if(Number.isFinite(goal)){const count=fs.readdirSync(path.join(OUT,'responses')).filter(f=>f.endsWith('.json')).map(f=>JSON.parse(fs.readFileSync(path.join(OUT,'responses',f)))).filter(r=>r.disposition==='accepted'&&r.training_target===j.training_target).length;if(count>=goal){console.log('Reached '+goal+' accepted rows for '+j.training_target);break;}}if(fs.existsSync(f.requests))throw Error('Pending request requires inspection: '+j.id);
 const a=route==='genspark'?genspark(page,model):model==='gemini-3.7-flash'?genspark(page):model==='kimi-k3'?kimi(page):configuredAdapter(page,model);
 let submitted=false,settings,selected_model,request;
 try{
 settings=await a.prepare();const blockFile=path.join(OUT,'blocked',model+'.json');if(fs.existsSync(blockFile))fs.unlinkSync(blockFile);await a.input().fill(j.prompt);selected_model=await a.verify();request={...j,settings,selected_model,interface:route==='genspark'||model==='gemini-3.7-flash'?'genspark-browser':(MODELS[model]?.site||'kimi')+'-browser',route:route||MODELS[model]?.site||'kimi',requested_at:new Date().toISOString()};save(f.requests,request);submitted=true;newSubmissions++;await a.send();console.log('Submitted '+j.id);
 let text='',provider_error=null,raw_candidates=[],quota_exhausted=false;try{text=await a.wait();}catch(e){if(!e.provider_error)throw e;provider_error=e.provider_error;raw_candidates=e.raw_candidates||[];quota_exhausted=Boolean(e.quota_exhausted);if(quota_exhausted)gensparkQuotaExhausted=true;}
 if(!provider_error){await a.verify();await a.verifyPrompt(j.prompt);}
 const reasons=provider_error?['provider_error: '+provider_error]:problems(text,known());
 const r={...request,text,text_sha256:digest(text),word_count:text?text.trim().split(/\s+/u).length:0,source_label_status:(route==='genspark'||model==='gemini-3.7-flash')?'experimental_platform_selected_model':'experimental_ui_selected_model',label_status:(route==='genspark'||model==='gemini-3.7-flash')?'experimental_platform_selected_model':'experimental_ui_selected_model',disposition:reasons.length?'rejected':'accepted',reasons,provider_error,raw_candidates,quota_exhausted,interface:route==='genspark'||model==='gemini-3.7-flash'?'genspark-browser':(MODELS[model]?.site||'kimi')+'-browser',conversation_url:page.url(),generated_at:new Date().toISOString(),identity_limitation:'Visible model selection only; no independent server model identity.'};
 save(f.raw,r);save(f.responses,r);console.log(r.disposition+' '+j.id+': '+r.word_count+' words '+reasons.join('; '));
 if(provider_error&&provider_error!=='ambiguous_multiple_response_candidates'){save(path.join(OUT,'blocked',model+'.json'),{reason:provider_error,failed_job:j.id});if(retryCapacity&&/capacity|Too many people|Unexpected token.*doctype/i.test(provider_error)&&++consecutiveCapacity<3){console.log('Capacity cooldown for '+model+': 60 seconds, then another planned prompt');await sleep(60000);}else blocked=true;}else consecutiveCapacity=0;
 }catch(e){save(path.join(OUT,'blocked',model+'.json'),{reason:e.message,submitted,pending_id:submitted?j.id:null});console.error(model+': '+e.message);blocked=true;}
 await sleep(2000);
 }
 }}));
 }finally{if(b)await b.close();fs.unlinkSync(lock);}
}
if(require.main===module)main().catch(e=>{console.error(e.message);process.exitCode=1});
module.exports={genspark,kimi,canRetryConfirmedFailure};
