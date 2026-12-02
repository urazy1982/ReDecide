"""Separate Transformers forward-only scoring. No vLLM imports, no gold."""
from common import *
import sys,time,inspect
import torch
from transformers import AutoModelForCausalLM
def main():
 spec=read(Path(sys.argv[1]));out=Path(sys.argv[2]);arm=spec['arm'];m=read(R/'preflight/environment.json')['models'][arm]
 panel=read(R/'reference-subset.json')['items']
 if spec['kind']=='reference-smoke':panel=panel[:1]
 torch.manual_seed(0);t=time.monotonic()
 model=AutoModelForCausalLM.from_pretrained(m['path'],dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True,trust_remote_code=False)
 model.eval();model.to('cuda')
 dtype_counts={}
 for p in model.parameters():dtype_counts[str(p.dtype)]=dtype_counts.get(str(p.dtype),0)+p.numel()
 impl=model.config._attn_implementation
 assert impl=='eager' and not model.training
 if arm=='BF16':assert set(dtype_counts)=={'torch.bfloat16'} and not getattr(model.config,'quantization_config',None)
 else:
  # Do not accept an unverified dequantized substitute.
  raise RuntimeError('NVFP4 representation verification not implemented for an unsupported local loader')
 config={'pid':os.getpid(),'checkpoint':m['revision'],'model_files':m['files'],'model_class':type(model).__name__,'quantization_config':getattr(model.config,'quantization_config',None),'device':str(next(model.parameters()).device),'execution_mode':'ordinary eager forward, no torch.compile','dtype_counts':dtype_counts,'attn_implementation':impl,'training':model.training,'gradient_mode':'torch.inference_mode','normalization':'torch.log_softmax float32','use_cache':False,'forward_signature':str(inspect.signature(model.forward)),'startup_seconds':time.monotonic()-t,'gpu':telemetry()}
 put(out/'runtime.json',config);t=time.monotonic()
 with (out/'records.jsonl').open('x') as f,torch.inference_mode():
  for p in panel:
   ids=torch.tensor([p['ids']],dtype=torch.long,device='cuda')
   assert ids.tolist()[0]==p['ids']
   # Public Qwen3 forward argument, if installed API supports it.
   kw={'logits_to_keep':1} if 'logits_to_keep' in inspect.signature(model.forward).parameters else {}
   result=model(input_ids=ids,use_cache=False,**kw)
   v=torch.log_softmax(result.logits[0,-1].float(),dim=-1)[p['option_ids']].cpu().tolist()
   assert len(v)==len(p['option_ids']) and all(math.isfinite(x) for x in v)
   best=max(range(len(v)),key=v.__getitem__);ordered=sorted(v)
   record={'id':p['id'],'input_sha256':p['input_sha256'],'realized_input_sha256':tokenhash(ids.tolist()[0]),'option_ids':p['option_ids'],'option_logprobs':v,'scored_position':len(p['ids']),'argmax_index':best,'highest_score':max(v),'margin':ordered[-1]-ordered[-2],'pid':os.getpid(),'technical_valid':True}
   f.write(json.dumps(record,allow_nan=False)+'\n');f.flush()
 put(out/'complete.json',{'rows':len(panel),'inference_seconds':time.monotonic()-t})
if __name__=='__main__':main()
