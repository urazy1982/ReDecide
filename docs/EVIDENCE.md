# ReDecide evidence archives

The original evidence archives are intended for the Zenodo record (CC BY 4.0) and are not included in this code snapshot. The following SHA-256 digests are retained from v1.0.0. Verify each original archive against its recorded digest before use. Historical SM120 archive filenames are retained for reproducibility; they do not denote the current project name.

## Primary, control and pilot blocks (used by `reproduce.py`)

| Archive | SHA-256 | Bytes | Content |
|---|---|---:|---|
| `SM120-Step4-Observational-20261201T071855045097Z-COMPLETE.zip` | `0f6fee10442eff1d0a6f3b2ad9f81c5292d5f12e97ac7e9190a7bd253c7b2602` | 9,138,473 | Qwen3-8B BF16/NVFP4, 20+20 fresh processes, Route A, 40,960 vectors |
| `SM120-Step5-20261201T115800889144Z-COMPLETE.zip` | `41bc566a278c79cd7f34a4a03faebdc5e88351f0102bfca26f385c74e4039b47` | 42,779,168 | Qwen3-8B BF16/NVFP4, 20+20 processes, Routes A/B, ABBA/BAAB, 163,840 vectors |
| `SM120-Step6-20261201T180600407232Z-COMPLETE.zip` | `841ec8024fc7290926eb715fd4979e7f2dc00a8dc3059be1801d5750f085a3ec` | 18,322,832 | Qwen3-8B NVFP4 KV-cache/attention controls (3×10 processes), BF16 Transformers reference (64 items × 3) |
| `SM120-LlamaPilot-llama-family-pilot-20261201T192913941354845Z.zip` | `6b1a1a48f90436b626226d0a920047bf8d8af468b6916c0e1822fda5192706dd` | 828,846 | Llama 3.1-8B-Instruct BF16/NVFP4, 4+4 processes, 128 items |

## Historical engineering stages (Supplement S1; not used in primary estimates)

| Archive | SHA-256 | Bytes | Disposition |
|---|---|---:|---|
| `SM120-Step0-20261126T142545396454Z.zip` | `4486681f543192fee75cade02355faa765ea620ecdc165eb69f2dc366f1c0aa9` | 79,231,641 | NOT PASS (logger-equivalence gate inconclusive) |
| `SM120-Step1-20261127T040633997988Z.zip` | `3490103314f2742b3d950789bbc608653160d6369ee561168abf8ce4fbd9a1b0` | 80,856,705 | Completed (engineering) |
| `SM120-Step2-20261127T165133Z-COMPLETE.zip` | `b03640c7d1eaf6696e594d7f62b15c02d943f0c0aa4a3052e4311903212eac1a` | 31,646,889 | Completed (descriptive controlled-eager pilot) |
| `SM120-Step3-20261130T185443776010Z-COMPLETE.zip` | `82277f6c4b32f687b35c78c51e2ebf04d1add8fe93b0d66ef87ad178954c4a61` | 1,472,454 | Completed (single outcome-selected diagnostic) |

## Notes

- Each archive contains frozen inputs, a plan, per-process launch, runtime and end manifests, worker logs, raw records, and seals.
- Accepted and failed attempts are both retained.
- Gold labels are stored separately from inference inputs.
- Raw logs retain local file-system paths, a user name in those paths, and the GPU UUID. They contain no credentials.
- The Llama pilot archive seals each process's records and worker log, and freezes code, inputs and plan. It has no archive-level `SHA256SUMS` file. A retrospective checksum list for all 74 archive members is in `docs/llama_provenance/` (check with `sha256sum -c` from the extracted archive directory). The archive was interrupted once after two primary processes; the operator's console output attributes this to the pre-launch GPU idle guard (11% utilization vs. 10% limit). No incident log is archived. Both Llama arms used the BF16 checkpoint's chat template with `date_string='01 Dec 2026'`.
