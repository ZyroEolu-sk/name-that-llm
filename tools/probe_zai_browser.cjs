const {chromium}=require('/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const OUT=path.resolve(__dirname,'../outputs/zai_access_pilot');
const jobs=[
 {id:'glm53_01',prompt:'Write a single paragraph of approximately 60 words explaining how a public library can strengthen a neighborhood. Use English. Return only the paragraph, without a title. Do not use tools.'},
 {id:'glm53_02',prompt:'Write a single paragraph of approximately 60 words describing a quiet railway station at dawn. Use English. Return only the paragraph, without a title. Do not use tools.'}
];
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
function save(id,data){fs.mkdirSync(OUT,{recursive:true});fs.writeFileSync(path.join(OUT,id+'.json'),JSON.stringify(data,null,2)+'\n',{flag:'wx'});}
async function check(p){if((await p.getByRole('button',{name:'Select a model',exact:true}).innerText()).trim()!=='GLM-5.3')throw Error('Wrong model');}
async function capture(p,j){
 let last='',stable=Date.now(),start=Date.now(),next=15000;
 while(Date.now()-start<180000){
  const text=(await p.locator('main .markdown-prose > p').allInnerTexts()).join('\n\n').trim();
  if(text!==last){last=text;stable=Date.now();}
  if(text && await p.locator('.copy-response-button').isVisible() && await p.locator('.regenerate-response-button').isVisible() && await p.locator('#send-message-button').isDisabled() && Date.now()-stable>=6000){
   await check(p);const n=text.split(/\s+/).length;
   if(n<40||n>90)throw Error('Unexpected word count');
   if(await p.locator('.copy-response-button').count()!==1)throw Error('Unexpected multiple answers');
   if(!(await p.locator('main').innerText()).includes(j.prompt))throw Error('Prompt mismatch');
   save(j.id,{...j,text,word_count:n,text_sha256:crypto.createHash('sha256').update(text).digest('hex'),
    requested_model:'glm-5.3',selected_model:'GLM-5.3',label_status:'experimental_ui_selected_model',
    identity_limitation:'UI-selected model, not independent server metadata',interface:'zai-browser',
    settings:'Web defaults; Effort Max observed before first probe',created_at:new Date().toISOString(),training_eligible:false});
   console.log('Saved '+j.id+': '+n+' words');return;
  }
  if(Date.now()-start>=next){console.log('Waiting '+j.id);next+=15000;}await sleep(2000);
 }
 throw Error('Timed out; inspect browser before retry');
}
(async()=>{const b=await chromium.connectOverCDP('http://127.0.0.1:9227');try{
 const p=b.contexts()[0].pages().find(p=>p.url().includes('chat.z.ai'));p.setDefaultTimeout(15000);
 if(process.argv.includes('--capture-first')){await capture(p,jobs[0]);return;}
 const j=jobs[1];if(fs.existsSync(path.join(OUT,j.id+'.json'))){console.log('Already saved');return;}
 if(fs.existsSync(path.join(OUT,j.id+'_request.json')))throw Error('Pending request; inspect before retry');
 await p.getByRole('button',{name:'Home',exact:true}).click();
 await p.getByRole('textbox',{name:'Send a Message',exact:true}).waitFor();
 if((await p.getByRole('button',{name:'Select a model',exact:true}).innerText()).trim()!=='GLM-5.3'){
 await p.getByRole('button',{name:'Select a model',exact:true}).click();
 await p.getByRole('button',{name:'model-item',exact:true}).filter({hasText:/^\s*GLM-5\.3\s*$/}).click();}
 await check(p);if(await p.locator('.copy-response-button').count())throw Error('Chat is not empty');
 await p.getByRole('textbox',{name:'Send a Message',exact:true}).fill(j.prompt);
 save(j.id+'_request',{...j,submitted_at:new Date().toISOString()});
 await p.getByRole('textbox',{name:'Send a Message',exact:true}).press('Enter');
 console.log('Submitted '+j.id);await capture(p,j);
}finally{await b.close();}})().catch(e=>{console.error(e.message);process.exitCode=1;});
