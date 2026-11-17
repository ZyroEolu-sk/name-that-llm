// Automate the visible AI Studio UI. Credentials stay in the dedicated browser profile.
const {chromium} = require(process.env.PLAYWRIGHT_MODULE ||
 '/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const ROOT = path.resolve(__dirname, '..');
const MODEL = process.argv[2];
if(!['gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash'].includes(MODEL)) throw Error('Specify an exact Flash model from the dataset');
const OUT = path.join(ROOT, 'outputs/aistudio_model_access', MODEL);

const RESPONSE = 'ms-chat-turn:not(.thought-activity-host) .chat-turn-container.model ms-prompt-chunk';
const sleep = ms => new Promise(r => setTimeout(r, ms));
const hash = s => crypto.createHash('sha256').update(s).digest('hex');
const probes = [
 {id:'access_04', prompt:'Write a single paragraph of approximately 60 words explaining how a public library can strengthen a neighborhood. Use English. Return only the paragraph, without a title.'},
 {id:'access_05', prompt:'Write a single paragraph of approximately 60 words describing a quiet railway station at dawn. Use English. Return only the paragraph, without a title.'}
];
function save(id, obj) {
 fs.mkdirSync(OUT, {recursive:true});
 const file=path.join(OUT,id+'.json');
 if(fs.existsSync(file)) throw Error('Refusing to overwrite '+file);
 fs.writeFileSync(file,JSON.stringify(obj,null,2)+'\n',{flag:'wx'});
}
async function dismiss(page) {
 const cookie=page.getByRole('button',{name:'Entendido',exact:true});
 if(await cookie.isVisible()) await cookie.click();
 const drive=page.getByRole('heading',{name:'Save your conversations in Google Drive (Recommended)',exact:true});
 if(await drive.isVisible()) await page.getByRole('button',{name:'Cancel',exact:true}).click();
}
async function settings(page) {
 const model=page.getByRole('button',{name:new RegExp('^Gemini .* '+MODEL.replaceAll('.', '\\.')+' ')});
 await model.waitFor({timeout:20000});
 const selected=await model.innerText();
 if(!selected.includes(MODEL)) throw Error('Exact model not selected');
 await page.getByRole('button',{name:'No API key selected',exact:true}).waitFor({timeout:5000});
 for(const name of ['Structured outputs','Code execution','Function calling',
 'Grounding with Google Search','Grounding with Google Maps','Browse the url context']) {
  const sw=page.getByRole('switch',{name,exact:true});
  if(await sw.getAttribute('aria-checked')==='true') {
   await sw.click();
   await page.waitForFunction(n=>Array.from(document.querySelectorAll('[role="switch"]'))
     .find(e=>e.getAttribute('aria-label')===n)?.getAttribute('aria-checked')==='false',name,{timeout:5000});
  }
 }
 const temp=page.getByRole('spinbutton',{name:'Temperature',exact:true});
 if(await temp.count()){await temp.fill('1');await temp.press('Tab');}
 const thinking=await page.getByRole('combobox',{name:'Thinking Level',exact:true}).innerText();
 // Keep the UI default thinking level and record it explicitly.
 return {model_selector:selected,temperature:await temp.count()?1:null,thinking_level:thinking.trim(),tools:false,api_key_selected:false};
}
async function collect(page,job,config) {
 const text=(await page.locator(RESPONSE).allInnerTexts()).join('\n\n').trim();
 if(!text) throw Error('No final model response');
 if(text.split(/\s+/).length<40 || text.split(/\s+/).length>90) throw Error('Probe length outside 40–90 words');
 const users=page.locator('ms-chat-turn .chat-turn-container.user ms-prompt-chunk');
 if(await users.count()!==1 || (await users.innerText()).trim()!==job.prompt)
  throw Error('Unexpected conversation history');
 const marker=page.getByRole('button',{name:new RegExp('^Gemini .* '+MODEL.replaceAll('.', '\\.')+' ')});
 if(await marker.count()!==1) throw Error('Model changed');
 return {...job,text,word_count:text.split(/\s+/).length,text_sha256:hash(text),
  requested_model:MODEL,label_status:'experimental_ui_selected_model',
  identity_limitation:'UI-selected model; not independently verified by server response metadata.',
  interface:'google-ai-studio-browser',settings:config,created_at:new Date().toISOString(),
  purpose:'access_smoke_test_only',training_eligible:false};
}
(async()=>{
 const browser=await chromium.connectOverCDP('http://127.0.0.1:9227',{timeout:10000});
 try {
 const page=await browser.contexts()[0].newPage();
 if(!page)throw Error('Open AI Studio in the dedicated browser first.');
 page.setDefaultTimeout(15000);
 if(process.argv.includes('--capture-first')) {
  await dismiss(page);
  if(await page.getByRole('button',{name:'Stop',exact:true}).isVisible())throw Error('Still generating');
  const prompt='Write a single paragraph of approximately 60 words explaining why autumn leaves change color. Use English. Return only the paragraph, without a title.';
  save('access_01',await collect(page,{id:'access_01',prompt},await settings(page)));
  console.log('Saved existing first probe.');
  return;
 }
 for(const job of probes) {
  const file=path.join(OUT,job.id+'.json');
  if(fs.existsSync(file)) {
   const old=JSON.parse(fs.readFileSync(file,'utf8'));
   if(old.prompt!==job.prompt || old.requested_model!==MODEL || !old.text)throw Error('Invalid existing record');
   console.log('Already saved: '+job.id);continue;
  }
  if(fs.existsSync(path.join(OUT,job.id+'_request.json')))
   throw Error('Pending request exists; inspect before retrying '+job.id);
  await page.goto('https://aistudio.google.com/prompts/new_chat?model='+MODEL,{waitUntil:'domcontentloaded'});
  await page.getByRole('textbox',{name:'Enter a prompt',exact:true}).waitFor({timeout:30000});
  await dismiss(page);
  const config=await settings(page);
  if(await page.locator('ms-chat-turn').count())throw Error('Expected an empty conversation');
  await page.getByRole('textbox',{name:'Enter a prompt',exact:true}).fill(job.prompt);
  save(job.id+'_request',{...job,settings:config,submitted_at:new Date().toISOString()});
  await page.getByRole('button',{name:'Run',exact:true}).click();
  console.log('Submitted '+job.id);
  const start=Date.now();let nextLog=15000,done=false,lastText='',stableSince=Date.now();
  while(Date.now()-start<180000) {
   await dismiss(page);
   const stop=await page.getByRole('button',{name:'Stop',exact:true}).isVisible();
   const count=await page.locator(RESPONSE).count();
   const current=(await page.locator(RESPONSE).allInnerTexts()).join('').trim();
   if(current!==lastText){lastText=current;stableSince=Date.now();}
   const feedback=await page.getByRole('button',{name:'Good response',exact:true}).isVisible();
   if(!stop && count===1 && current && feedback && Date.now()-stableSince>=6000) {done=true;break;}
   if(Date.now()-start>nextLog){console.log('Waiting '+job.id+' '+Math.round((Date.now()-start)/1000)+'s');nextLog+=15000;}
   await sleep(2000);
  }
  if(!done)throw Error('No completed response in 180 seconds; inspect browser before retrying');
  const record=await collect(page,job,config);
  save(job.id,record);
  console.log('Saved '+job.id+': '+record.word_count+' words');
  await sleep(3000);
 }
 } finally {await browser.close();}
})().catch(e=>{console.error(e.message);process.exitCode=1;});
