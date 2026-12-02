from common import *
import importlib.metadata as md
from transformers import AutoConfig
from transformers.quantizers.auto import AutoHfQuantizer,AUTO_QUANTIZER_MAPPING
def main():
 m=read(R/'preflight/environment.json')['models']['NVFP4']
 cfg=AutoConfig.from_pretrained(m['path'],local_files_only=True,trust_remote_code=False)
 packages={}
 for n in ['transformers','nvidia-modelopt','modelopt','compressed-tensors','accelerate']:
  try:packages[n]=md.version(n)
  except md.PackageNotFoundError:packages[n]=None
 out={'checkpoint':m['revision'],'checkpoint_quantization_config':cfg.quantization_config,'installed_quantizer_types':sorted(AUTO_QUANTIZER_MAPPING),'packages':packages}
 try:
  q=AutoHfQuantizer.from_config(cfg.quantization_config,pre_quantized=True)
  out['quantizer']=type(q).__name__;out['decision']='NOT_VERIFIED'
 except Exception as e:
  out['exception_type']=type(e).__name__;out['error']=str(e);out['decision']='NVFP4_REFERENCE_NOT_FEASIBLE'
 assert out['decision']=='NVFP4_REFERENCE_NOT_FEASIBLE', 'Exact loader support unexpectedly present; require further representation verification'
 out['reason']='Exact checkpoint declares modelopt; installed Transformers auto quantizer rejects that configuration. No compatible representation verified; no config rewrite, conversion, alternate checkpoint, or install.'
 put(R/'preflight/nvfp4-reference-capability.json',out)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
