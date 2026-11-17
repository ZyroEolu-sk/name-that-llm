// Read only the response Copy action; preserve source text and rendered evidence.
const fs=require('node:fs'),crypto=require('node:crypto');
const implementationHash=crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex');
async function copyGensparkMarkdown(page){
 const response=page.locator('.answer-markdown');
 if(await response.count()!==1)throw Error('Expected exactly one Genspark response');
 await page.getByRole('button',{name:/^Stop( generating)?$/i}).waitFor({state:'hidden',timeout:20000});
 const rendered=(await response.innerText()).trim(),url=page.url();
 const button=page.getByRole('button',{name:'Copy',exact:true});
 if(await button.count()!==1)throw Error('Expected exactly one response Copy control');
 await page.bringToFront();
 await page.evaluate(()=>{
  if(window.__ntlGensparkCopy)throw Error('Copy already active');
  const state={text:null,original:navigator.clipboard.writeText,originalWrite:navigator.clipboard.write};
  state.handler=e=>{const active=document.activeElement;state.text=e.clipboardData?.getData('text/plain')||
   (active&&['TEXTAREA','INPUT'].includes(active.tagName)?active.value.slice(active.selectionStart,active.selectionEnd):window.getSelection().toString());e.preventDefault();};
  window.__ntlGensparkCopy=state;document.addEventListener('copy',state.handler);
  navigator.clipboard.writeText=async text=>{state.text=String(text);};
  navigator.clipboard.write=async items=>{for(const item of items)if(item.types.includes('text/plain'))state.text=await (await item.getType('text/plain')).text();};
 });
 try{
  await button.click();
  await page.waitForFunction(()=>window.__ntlGensparkCopy.text!==null,{}, {timeout:5000});
  const text=(await page.evaluate(()=>window.__ntlGensparkCopy.text)).trim();
  if(!text||page.url()!==url||(await response.innerText()).trim()!==rendered)throw Error('Response changed during capture');
  return {text,evidence:{method:'genspark_response_copy_v1',implementation_sha256:implementationHash,
   rendered_text:rendered,source_sha256:crypto.createHash('sha256').update(text).digest('hex'),
   captured_at:new Date().toISOString(),text_rewritten:false,system_clipboard_changed:false}};
 }finally{
  await page.evaluate(()=>{const s=window.__ntlGensparkCopy;if(s){document.removeEventListener('copy',s.handler);navigator.clipboard.writeText=s.original;navigator.clipboard.write=s.originalWrite;delete window.__ntlGensparkCopy;}});
 }
}
module.exports={copyGensparkMarkdown};
