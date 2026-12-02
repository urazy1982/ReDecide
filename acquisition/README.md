# Acquisition code (provenance)

Byte-identical copies of the code sealed inside each evidence archive:

| Folder | Source inside archive | Block |
|---|---|---|
| `step4/` | `code/` | Step 4, 40 ordinary fresh processes, Route A |
| `step5/` | `code/`, `operations/resume.py` | Step 5, 40 processes, Routes A and B, ABBA/BAAB |
| `step6/` | `source/` | Step 6 targeted KV-cache/attention controls and BF16 reference |
| `llama_pilot/` | `code/`, `recovery/resume_v1.py` | Llama 3.1-8B pilot |

The scripts hard-code the original machine's paths and require the exact environment recorded in each archive's preflight manifest. They are published to document what was executed, not as a portable tool. The Step 0–3 engineering code is contained in the historical archives on Zenodo.
