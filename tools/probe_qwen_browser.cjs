// Qwen UI smoke tests. Browser login/profile stays outside the repository.
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || '/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const OUT=path.resolve(__dirname,'../outputs/qwen_access_pilot');
const ANSWER='.response-message-content.phase-answer';
const USER='.chat-user-message';
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const jobs=[
 {id:'qwen_01',prompt:'Write one English sentence explaining why libraries are useful. Return only the sentence.',min:5,max:60},
 {id:'qwen_02',prompt:'Write a single paragraph of approximately 60 words explaining how a public library can strengthen a neighborhood. Use English. Return only the paragraph, without a title.',min:40,max:90},
 {id:'qwen_03',prompt:'Write a single paragraph of approximately 60 words describing a quiet railway station at dawn. Use English. Return only the paragraph, without a title.',min:40,max:90}
];
function save(id,data){fs.mkdirSync(OUT,{recursive:true});fs.writeFileSync(path.join(OUT,id+'.json'),JSON.stringify(data,null,2)+'\n',{flag:'wx'});}
async function verify(page){
 if(await page.getByRole('dialog',{name:'Confirm your age to continue',exact:true}).isVisible())throw Error('User must confirm age in the browser.');
 const model=(await page.getByRole('button',{name:'Select Model',exact:true}).innerText()).trim();
 if(model!=='Qwen3.8-Max')throw Error('Unexpected selected model: '+model);
 return model;
}
async function waitComplete(page){
 let last='',stable=Date.now(),next=15000;const start=Date.now();
 while(Date.now()-start<180000){
  const text=(await page.locator(ANSWER).allInnerTexts()).join('\n\n').trim();
  if(text!==last){last=text;stable=Date.now();}
  const stop=await page.getByRole('button',{name:'Stop',exact:true}).isVisible();
  const copy=await page.getByRole('button',{name:'Copy',exact:true}).isVisible();
  if(text && !stop && copy && Date.now()-stable>=6000)return text;
  if(Date.now()-start>=next){console.log('Waiting '+Math.round((Date.now()-start)/1000)+'s');next+=15000;}
  await sleep(2000);
 }
 throw Error('No completed response after 180s. Inspect browser before retrying.');
}
async function capture(page,job){
 await verify(page);const text=await waitComplete(page);
 const users=await page.locator(USER).allInnerTexts();
 if(users.length!==1 || users[0].trim()!==job.prompt)throw Error('Unexpected conversation history');
 if(await page.locator(ANSWER).count()!==1)throw Error('Unexpected answer count');
 const words=text.split(/\s+/).length;
 if(words<job.min || words>job.max)throw Error('Response length outside probe bounds');
 const mode=await page.getByRole('button',{name:'Select Mode',exact:true}).innerText();
 const data={...job,text,word_count:words,text_sha256:crypto.createHash('sha256').update(text).digest('hex'),
 requested_model:'qwen3.8-max',selected_model:'Qwen3.8-Max',
 label_status:'experimental_ui_selected_model',identity_limitation:'UI selection, not independent server model metadata.',
 mode_control:mode,parameter_control:'Web defaults (Auto observed); temperature and seed not controlled',
 interface:'qwen-browser',guest:await page.getByRole('button',{name:'Log in',exact:true}).isVisible(),
 created_at:new Date().toISOString(),training_eligible:false,purpose:'access_smoke_test_only'};
 save(job.id,data);console.log('Saved '+job.id+': '+words+' words');
}
(async()=>{
 const b=await chromium.connectOverCDP('http://127.0.0.1:9227');
 try{
 const page=b.contexts()[0].pages().find(p=>p.url().startsWith('https://chat.qwen.ai/'));
 if(!page)throw Error('Open Qwen in the dedicated browser.');
 page.setDefaultTimeout(15000);
 if(process.argv.includes('--capture-first')){await capture(page,jobs[0]);return;}
 for(const job of jobs.slice(1)){
  const file=path.join(OUT,job.id+'.json');
  if(fs.existsSync(file)){
   const d=JSON.parse(fs.readFileSync(file,'utf8'));
   if(d.prompt!==job.prompt || d.requested_model!=='qwen3.8-max' || !d.text)throw Error('Invalid saved response');
   console.log('Already saved '+job.id);continue;
  }
  if(fs.existsSync(path.join(OUT,job.id+'_request.json')))throw Error('Pending request exists; inspect before retrying '+job.id);
  await page.getByRole('button',{name:'New Chat',exact:true}).click();
  await page.getByRole('textbox',{name:'How can I help you today?',exact:true}).waitFor();
  if((await page.getByRole('button',{name:'Select Model',exact:true}).innerText()).trim()!=='Qwen3.8-Max'){
   await page.getByRole('button',{name:'Select Model',exact:true}).click();
   await page.getByRole('option',{name:'Qwen3.8-Max The flagship of Qwen3.8 model delivering state-of-the-art performance.',exact:true}).click();
   await page.keyboard.press('Escape');
  }
  await verify(page);
  if(await page.locator(USER).count() || await page.locator(ANSWER).count())throw Error('New conversation not empty');
  await page.getByRole('textbox',{name:'How can I help you today?',exact:true}).fill(job.prompt);
  save(job.id+'_request',{...job,submitted_at:new Date().toISOString()});
  await page.getByRole('button',{name:'Send',exact:true}).click();
  console.log('Submitted '+job.id);
  await capture(page,job);
  await sleep(3000);
 }
 }finally{await b.close();}
})().catch(e=>{console.error(e.message);process.exitCode=1;});
