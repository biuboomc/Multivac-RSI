// Opt-in DSH client extension. Not automatically enabled by the platform.
import {createHash} from 'node:crypto';
import {AsyncLocalStorage} from 'node:async_hooks';
export const name='multivac-rsi-dsh-request-identity';
export const inject=['agents','llm'];
export function apply(ctx,config){
  if(!/^[A-Za-z][A-Za-z0-9-]{0,63}$/.test(config.header??'') ||
     !/^[A-Za-z0-9._:-]{1,128}$/.test(config.namespace??'') || typeof config.provider!=='string' || !config.provider ||
     ['authorization','host','content-length','content-type','transfer-encoding','connection'].includes(config.header.toLowerCase()))throw new Error('invalid identity configuration');
  const base=new URL(config.baseURL);
  if(!['http:','https:'].includes(base.protocol)||base.username||base.password||base.search||base.hash)throw new Error('invalid driver endpoint');
  const endpoints=new Set([
    base.href.replace(/\/$/,'')+'/chat/completions',base.href.replace(/\/$/,'')+'/responses']);
  const slots=new Map();const scope=new AsyncLocalStorage();const original=globalThis.fetch;
  ctx.on('agent/request',(payload,next)=>{
    const id=payload.agent?.session?.id;
    if(typeof id!=='string' || !Number.isSafeInteger(payload.turn) || payload.turn<1 ||
       !Number.isSafeInteger(payload.step) || payload.step<1)throw new Error('missing SDK request coordinates');
    slots.set(id,{turn:payload.turn,step:payload.step});return next();
  });
  ctx.on('llm/stream',(options,next)=>{
    if(options.provider!==config.provider)return next();
    if(options.purpose!==undefined)throw new Error('auxiliary identity requires a separate verified client contract');
    const slot=slots.get(options.sessionId);
    if(!slot)throw new Error('missing SDK request slot');
    const identity='req-'+createHash('sha256').update(JSON.stringify([
      'sdk-coordinate-v1',config.namespace,options.sessionId,slot.turn,slot.step,options.provider,options.model])).digest('hex');
    return (async function*(){
      const iterator=next()[Symbol.asyncIterator]();
      try{
        while(true){const item=await scope.run(identity,()=>iterator.next());if(item.done)return;yield item.value;}
      }finally{if(iterator.return)await scope.run(identity,()=>iterator.return());}
    })();
  });
  const wrapped=function(input,init){
    const url=input instanceof Request?input.url:String(input);
    if(!endpoints.has(url))return original.call(globalThis,input,init);
    const identity=scope.getStore();if(!identity)throw new Error('unscoped driver HTTP request');
    const headers=new Headers(init?.headers??(input instanceof Request?input.headers:undefined));
    const previous=headers.get(config.header);if(previous!==null && previous!==identity)throw new Error('request identity collision');
    headers.set(config.header,identity);
    return original.call(globalThis,input,{...init,headers});
  };
  globalThis.fetch=wrapped;
  ctx.on('dispose',()=>{if(globalThis.fetch===wrapped)globalThis.fetch=original;slots.clear();});
}
