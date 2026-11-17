const test=require('node:test'), assert=require('node:assert/strict');
const {genspark,canRetryConfirmedFailure}=require('../tools/collect_augmentation_pilot.cjs');
test('Genspark quota notifications stop capture before any model paragraph is accepted',async()=>{
 const p={locator:selector=>{assert.equal(selector,'body');return {innerText:async()=>"You've used all your credits. Kindly visit this page to add more: upgrade"};}};
 await assert.rejects(genspark(p,'kimi-k3').wait(),e=>e.quota_exhausted===true&&Boolean(e.provider_error));
});
test('resumption can explicitly retry confirmed quota failures but never unknown or accepted results',()=>{
 const r={disposition:'rejected',text:'',provider_error:'qwen_daily_model_limit',backend_completion_unknown:false};
 assert.equal(canRetryConfirmedFailure(r),false);
 assert.equal(canRetryConfirmedFailure(r,{quota:true}),true);
 assert.equal(canRetryConfirmedFailure({...r,backend_completion_unknown:true},{quota:true}),false);
 assert.equal(canRetryConfirmedFailure({...r,disposition:'accepted'},{quota:true}),false);
 assert.equal(canRetryConfirmedFailure({...r,provider_error:'Timed out'},{quota:true,capacity:true}),false);
 assert.equal(canRetryConfirmedFailure({...r,provider_error:'Model at capacity'},{capacity:true}),true);
 assert.equal(canRetryConfirmedFailure({...r,provider_error:'ambiguous_multiple_response_candidates'},{capacity:true,quota:true}),false);
});
