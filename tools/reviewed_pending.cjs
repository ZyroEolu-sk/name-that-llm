// Reviewed uncertain requests remain immutable and are NEVER resubmitted.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const ROOT=path.resolve(__dirname,'..');
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
function reviewedPending(directory,model,root=ROOT){
 const file=path.join(root,'data/augmentation/v006_pending_reviews.json');
 if(!fs.existsSync(file))return new Set();
 const row=JSON.parse(fs.readFileSync(file)).reviews?.[path.basename(directory)+':'+model];
 if(row?.action!=='skip_uncertain_and_continue_unsubmitted')return new Set();
 const evidence=path.join(root,row.preflight_path||'');
 if(!fs.existsSync(evidence)||!fs.statSync(evidence).isFile()||sha(evidence)!==row.preflight_sha256)return new Set();
 const check=JSON.parse(fs.readFileSync(evidence));
 if(check.model!==model||check.passed!==true||check.submitted!==false)return new Set();
 return new Set(Object.entries(row.requests||{}).filter(([job,digest])=>{
  const request=path.join(directory,'requests',job+'.json');
  return job.startsWith(model+'__')&&fs.existsSync(request)&&sha(request)===digest;
 }).map(([job])=>job));
}
function reviewedBlock(directory,model,root=ROOT){
 const ids=reviewedPending(directory,model,root),block=path.join(directory,'blocked',model+'.json');
 if(!ids.size||!fs.existsSync(block))return false;
 const row=JSON.parse(fs.readFileSync(path.join(root,'data/augmentation/v006_pending_reviews.json'))).reviews[path.basename(directory)+':'+model];
 const value=JSON.parse(fs.readFileSync(block));
 return sha(block)===row.block_sha256&&ids.has(value.pending_id)&&value.backend_completion_unknown===true;
}
module.exports={reviewedPending,reviewedBlock};
