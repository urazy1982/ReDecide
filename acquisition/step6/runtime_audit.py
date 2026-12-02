"""Parse only ordinary public startup logs. No runtime instrumentation."""
from common import *
import re
def extract(log):
 lines=log.splitlines();cfgs=[l for l in lines if 'Initializing a V1 LLM engine' in l]
 if len(cfgs)!=1:raise ValueError('Missing or multiple ordinary engine configuration lines')
 c=cfgs[0]
 def value(k):
  m=re.search(r'(?<![\w])'+re.escape(k)+r'=([^,]+)',c)
  return m.group(1) if m else None
 def dictval(k):
  m=re.search(r"['\"]"+re.escape(k)+r"['\"]\s*:\s*(<[^>]+>|[^,}]+)",c)
  return m.group(1).strip() if m else None
 att=[]
 for l in lines:
  if 'Using' not in l or 'backend' not in l.lower():continue
  m=re.search(r'Using (?:AttentionBackendEnum\.)?([A-Z][A-Z0-9_]+) (?:attention )?backend',l)
  if m and m.group(1) in ['FLASH_ATTN','FLASHINFER','TRITON_ATTN','FLEX_ATTENTION']:att.append(m.group(1))
 att=sorted(set(att))
 q=[l for l in lines if 'resolved query dtypes' in l]
 warnings={'k_scale_dtype_conversion':sum('k_scale' in l and 'dtype' in l and 'Attempted to load weight' in l for l in lines),'v_scale_dtype_conversion':sum('v_scale' in l and 'dtype' in l and 'Attempted to load weight' in l for l in lines),'fp8_kv_accuracy':sum('fp8' in l.lower() and 'cache' in l.lower() and 'accuracy' in l.lower() for l in lines)}
 return {'engine_config_line':c,'engine_pids':sorted(set(re.findall(r'EngineCore pid=(\d+)',log))),'model_compute_dtype':value('dtype'),'quantization':value('quantization'),'kv_cache_dtype':value('kv_cache_dtype'),'attention_backends':att,'attention_backend_lines':[l for l in lines if 'attention backend' in l.lower() or 'Using AttentionBackendEnum' in l or 'Using FlashAttention version' in l],'resolved_query_dtype_lines':q,'prefix_caching':value('enable_prefix_caching'),'chunked_prefill':value('enable_chunked_prefill'),'context':value('max_seq_len'),'enforce_eager':value('enforce_eager'),'compilation_mode':dictval('mode'),'compilation_backend':dictval('backend'),'cuda_graph_mode':dictval('cudagraph_mode'),'cuda_graph_capture_lines':[l for l in lines if 'Graph capturing finished' in l or 'CUDA graph pool memory' in l],'flashinfer_autotune':value('enable_flashinfer_autotune'),'autotune_lines':[l for l in lines if 'autotune' in l.lower() and ('Using FlashInfer autotune cache' in l or 'Autotuning process' in l or 'Running FlashInfer autotune' in l)],'activation_quantization_fusion':dictval('fuse_act_quant'),'kv_capacity_lines':[l for l in lines if 'Available KV cache memory' in l or 'GPU KV cache size' in l or 'Free memory on device' in l],'quantization_lines':[l for l in lines if 'NVFP4 GEMM' in l or 'NVFP4' in l and 'quantization' in l.lower()],'warnings':warnings,'warning_lines':[l for l in lines if ('k_scale' in l or 'v_scale' in l) and 'dtype' in l or 'fp8' in l.lower() and 'cache' in l.lower() and 'accuracy' in l.lower()],'runner_v2':'Using V2 Model Runner' in log}
def validate(a,arm):
 if a['model_compute_dtype']!='torch.bfloat16' or a['quantization']!='modelopt_fp4' or a['context']!='1024' or not a['runner_v2']:raise ValueError('Unexpected model dtype/quantization/context/runner')
 if a['kv_cache_dtype']!=('fp8_e4m3' if arm=='A0' else 'bfloat16'):raise ValueError('Effective KV-cache dtype mismatch: '+str(a['kv_cache_dtype']))
 if len(a['attention_backends'])!=1:raise ValueError('Effective attention backend unverified: '+str(a['attention_backends']))
 if arm in ['A0','A2'] and a['attention_backends']!=([ 'FLASHINFER'] if arm=='A0' else ['FLASH_ATTN']):raise ValueError('Effective attention backend mismatch: '+str(a['attention_backends']))
 if not a['cuda_graph_capture_lines'] or not a['kv_capacity_lines'] or len(a['engine_pids'])!=1:raise ValueError('Missing graph/capacity/process evidence')
 # Explicit effective dtype configuration corroborated by decoded backend dtype logs where available.
 for l in a['resolved_query_dtype_lines']:
  if arm=='A0' and 'kv_cache_dtype=torch.float8_e4m3fn' not in l:raise ValueError('Resolved FlashInfer storage dtype mismatch')
  if arm!='A0' and 'kv_cache_dtype=torch.bfloat16' not in l:raise ValueError('Resolved FlashInfer storage dtype mismatch')
 return True
