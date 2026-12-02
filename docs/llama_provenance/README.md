# Llama pilot provenance

## Rendering policy

Both arms used the BF16 checkpoint’s chat template with the fixed date string `01 Dec 2026`. The native templates rendered different text on all 160 items. The shared policy passed the token-ID and option-ID parity checks on 32 smoke and 128 primary items. The NVFP4 pilot therefore measures this shared-template deployment. Evidence is in `preflight/prompt-parity.json` and `code/pilot.py` inside the original pilot ZIP.

## Original acquisition and recovery

The operator-provided console excerpt in the study correspondence reports two accepted primary starts followed by a pre-launch idle-guard error. The GPU reported 11% utilization against a maximum of 10%. The archived controller implements this guard, and the ZIP includes `recovery/resume_v1.py`. The original archive contains no controller incident log documenting that event or the source of the utilization. The console excerpt is the source of this explanation. The package records successful completion for two smoke and eight primary processes.

## Integrity and naming

The original file is `SM120-LlamaPilot-llama-family-pilot-20261201T192913941354845Z.zip`. Its filename omits COMPLETE. The original external ZIP receipt identifies the entire archive. The original ZIP contains nine frozen file hashes and ten process seals covering records and worker logs. It has no root-level SHA256SUMS. The receipt, frozen hashes, exit statuses and process seals were checked during the earlier evidence review.

The adjacent `LlamaPilot_members_retrospective.sha256` was generated during the earlier documentation revision for all 74 original members. It can be checked with `sha256sum -c` from the directory containing the extracted original ZIP. It records the contents of the copy identified by the original receipt. The handoff's outer SHA256SUMS covers the distributed review files separately.
