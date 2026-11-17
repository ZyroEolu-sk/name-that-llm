// One access check per selected model; never exports training data.
const fs=require('node:fs'),path=require('node:path');
const {MODELS,STATUS,adapter,textHash}=require('./generate_browser_batch.cjs');
const OUT=path.resolve(__dirname,'../outputs/browser_access_recheck_v001');
const PROMPT='Write a single paragraph of approximately 60 words explaining how a public library can strengthen a neighborhood. Use English. Return only the paragraph, without a title. Do not use tools.';
const save=(file,data)=>fs.writeFileSync(file,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
async function main(){
 const models=process.argv.slice(2);
 if(!models.length)models.push('gemini-3.1-pro-preview','gemini-3.6-flash','glm-5.3');
 if(new Set(models).size!==models.length||models.some(m=>!MODELS[m]))throw Error('Choose unique exact model IDs from the browser runner');
 fs.mkdirSync(OUT,{recursive:true});
 // Preflight every selected job before opening a browser or submitting anything.
 for(const model of models){
  if(fs.existsSync(path.join(OUT,model+'_request.json'))&&!fs.existsSync(path.join(OUT,model+'.json')))
   throw Error('Pending request; inspect before resending: '+model);
 }
 const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');
 const browser=await chromium.connectOverCDP(process.env.BROWSER_CDP_URL||'http://127.0.0.1:9227');
 try{
  for(const model of models){
   const resultFile=path.join(OUT,model+'.json');
   if(fs.existsSync(resultFile)){console.log('Already checked '+model);continue;}
   const page=await browser.contexts()[0].newPage();page.setDefaultTimeout(15000);
   const a=adapter(page,model);
   let settings=null,submitted=false;
   const started_at=new Date().toISOString();
   try{
    settings=await a.prepare();
    await a.input().fill(PROMPT);await a.verify();
    save(path.join(OUT,model+'_request.json'),{model,prompt:PROMPT,settings,started_at,label_status:STATUS,training_eligible:false,purpose:'access_smoke_test_only'});
    submitted=true;
    await a.send();console.log('Submitted one check: '+model);
    let text='',provider_error=null;
    try{text=await a.wait();}catch(error){if(!error.provider_error)throw error;provider_error=error.provider_error;}
    await a.verify();await a.verifyPrompt(PROMPT);
    const word_count=text?text.split(/\s+/u).length:0;
    const format_valid=word_count>=40&&word_count<=90&&!/[\r\n]/u.test(text);
    const result={model,prompt:PROMPT,text,text_sha256:textHash(text),word_count,format_valid,
     status:provider_error?'provider_error':'responded',provider_error,settings,
     label_status:STATUS,interface:MODELS[model].site+'-browser',conversation_url:page.url(),
     started_at,observed_at:new Date().toISOString(),training_eligible:false,purpose:'access_smoke_test_only'};
    save(resultFile,result);
    console.log(JSON.stringify({model,status:result.status,word_count,format_valid,provider_error}));
   }catch(error){
    if(submitted){
     console.error('Uncertain submitted request: '+model+'; '+error.message);
     throw error;
    }
    save(resultFile,{model,status:'preflight_error',error:error.message,started_at,
     observed_at:new Date().toISOString(),training_eligible:false,purpose:'access_smoke_test_only'});
    console.log(JSON.stringify({model,status:'preflight_error',error:error.message}));
   }
  }
 }finally{await browser.close();}
}
if(require.main===module)main().catch(e=>{console.error(e.message);process.exitCode=1;});
