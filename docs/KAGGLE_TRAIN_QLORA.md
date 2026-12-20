# Kaggle runbook: QLoRA SFT of Qwen3-8B-Base (scripts/train_qlora_sft.py) - GATED, NOT YET RUN

Status: DRAFT prepared on 2026-12-03 as Phase 3 preparation. The script has NOT been run on a GPU. Per
docs/ROADMAP.md "Training rule", no Track B training is allowed before the Phase 1 gate (G2, legal
reading, is not met). The script refuses to train without `--confirm-phase1-gate-cleared`, which is a
statement by the owner and not an automatic check. Until then only `--dry-run` and, since D11 (2026-12-03),
`--smoke` are meant to be used. `--smoke` loads the model, wires LoRA, builds the trainer, checks one real batch
and stops: no `train()`, no forward or backward pass, no adapter saved. It needs `--confirm-smoke-only-no-training`,
not the gate flag.

## What was checked and what was not

| Item | State |
| --- | --- |
| Instruction recovery from Track A tags, ChatML rendering, label masking, padding, train/validation split, CLI refusal without the gate, dry-run | Tested on CPU with a fake tokenizer (tests/test_train_qlora_sft.py); mutation-tested (106 of 106 mutants killed). The `--smoke` and training control flow (what is called and what is not) is tested against fake torch/transformers/peft/trl objects, so it does not check the real libraries |
| Real Qwen3-8B-Base tokenizer: that `<\|im_start\|>`, `<\|im_end\|>`, `<\|endoftext\|>` are single tokens, pad token, boundary effects | Verified by the dry run of 2026-12-03 (docs/EXPERIMENTS.md): ids 151644, 151645, 151643, pad 151643, 0 boundary mismatches on the contrast data |
| Model download at the pinned revision, 4-bit loading, peft wrapping (fp32 LoRA parameters), building `SFTConfig` with the installed TRL | Seen in the first smoke run of 2026-12-04 (docs/EXPERIMENTS.md): 16.4 GB downloaded, 399 weights loaded, 43,646,976 trainable parameters, no `SFTConfig` field dropped on TRL 1.19.0 |
| `SFTTrainer` accepting pre-tokenized rows with the project's collator, the real-batch masking check | Seen in the second smoke run of 2026-12-04 (docs/EXPERIMENTS.md), launched with `CUDA_VISIBLE_DEVICES=0`: trainer built on TRL 1.19.0, columns present, masking check passed on a real batch; peak GPU memory 5.83 GiB after loading, before any forward pass |
| Forward and backward pass, fp16 stability (finite loss), memory during training on a T4, 8-bit paged optimiser, saving the adapter | NOT verified. D11 does not allow any of these. Checked once on 2026-12-19 with `--pipeline-check` (3 optimizer steps, D33, EXPERIMENTS): finite loss and grad norm in fp16, peak 6.26 GiB, 8-bit paged optimiser stepped, adapter written. Only for short rows (about 37 tokens each); reloading the adapter, long rows and longer runs are NOT verified. Training itself needs the Phase 1 gate |
| Hyperparameters | PROPOSALS (r=16, alpha=32, dropout 0.05, lr 2e-4, 3 epochs, batch 1 x accumulation 16, max length 1024, cosine, 3% warmup, paged 8-bit AdamW). No earlier written instruction from the owner was found |
| Library versions on the Kaggle image | Seen on 2026-12-03 and 2026-12-04 (EXPERIMENTS.md): torch 2.11.0+cu130, transformers 5.20.2, peft 0.21.2, accelerate 1.15.0, datasets 4.8.5, Python 3.13.16; `trl` and `bitsandbytes` were not preinstalled, `pip install trl bitsandbytes` gave trl 1.19.0 and bitsandbytes 0.50.2. The run records the versions in its manifest. First successful run (B1, 2026-12-19, D33, EXPERIMENTS): Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, trl 1.20.0, peft 0.21.2, bitsandbytes 0.51.0, accelerate 1.15.0, datasets 4.8.5. Cell 2 now pins `trl==1.20.0` and `bitsandbytes==0.51.0`, the two libraries installed by `pip`. The others come with the Kaggle image and are not pinned here (cell 2 has no `-U` and leaves them as they are): compare the list printed by cell 1 with the list above and record any difference. Versions of transitive dependencies and the OS image of the notebook: NOT RECORDED. These versions were tested only by the B1 run (3 optimizer steps); the smoke runs used trl 1.19.0 and bitsandbytes 0.50.2 |

## DataCollatorForCompletionOnlyLM

The request named `DataCollatorForCompletionOnlyLM`. It does not appear in the TRL v0.25.0 documentation and a
Hugging Face forum thread reports that it was removed in late 2025 (exact version NOT verified). The script
therefore does not import it. Response-only loss is done by the project's own tested code: the prompt part
of each example gets label -100 (`encode_pair`), `ResponseOnlyCollator` pads, and the first real batch is
checked before training starts (`check_batch_masking`). The loss covers the response and the closing
`<|im_end|>`.

## Format

ChatML written by the script, not taken from the tokenizer's chat template (which was not verified):

```
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>
```

No system message by default (`--system` adds one). The training data are the existing Track A pairs
(`### User:` / `### Assistant:` tags); the instruction is recovered from the tags and re-rendered. Inference
with the adapter must use the same rendering and stop at `<|im_end|>` (its id is in the manifest).

## Data

The script reads any number of JSONL files of `{"prompt","response"}` pairs. What to train on is an owner
decision. The only Track B candidates that exist today are the synthetic contrast pairs
(`scripts/make_contrast_data.py`, D-09) and refusal pairs (`scripts/make_refusal_data.py`); the domain data
for Track B (D-06 v2) is not built. Validation is split by instruction hash (default 5%), so repeated
pairs (`--repeat`) never straddle the split.

## Cells (GPU T4 x2 is available; the script uses one GPU; Internet: on; dataset PRIVATE)

```python
# 1. GPU and library versions (record them)
!nvidia-smi -L
!pip list 2>/dev/null | grep -i -E "^(torch|transformers|trl|peft|bitsandbytes|accelerate|datasets) "
```

```python
# 2. Only for libraries missing from the listing above (on 2026-12-03: trl and bitsandbytes). No -U, so the
#    preinstalled torch, transformers and peft are left as they are. trl and bitsandbytes are pinned to the versions of
#    the B1 run (2026-12-19, D33); print the versions again and compare them with the table at the top.
!pip -q install trl==1.20.0 bitsandbytes==0.51.0
!pip list 2>/dev/null | grep -i -E "^(torch|transformers|trl|peft|bitsandbytes|accelerate|datasets) "
```

```python
# 3. Code: a fixed commit, written down in the notes
!git clone -q https://github.com/zerforge/Aegis-Core.git && git -C Aegis-Core log -1 --oneline
```

```python
# 4. Dry run: tokenizer, data and masking only (no model, no GPU needed). Read the printed JSON:
#    boundary_token_mismatches, dropped_too_long, special_token_ids, train_rows, val_rows.
!python Aegis-Core/scripts/train_qlora_sft.py --dry-run \
  --train /kaggle/input/<your-private-dataset>/contrast_train.jsonl \
  --output-dir /kaggle/working/aegis-qwen3-qlora-v0
```

```python
# 4b. Smoke test (D11): needs the GPU. Loads the model and stops before training; writes smoke_manifest.json.
#     Run after cell 2 (trl and bitsandbytes installed). Accelerator must be a GPU T4.
!CUDA_VISIBLE_DEVICES=0 python Aegis-Core/scripts/train_qlora_sft.py --smoke --confirm-smoke-only-no-training \
  --train /kaggle/input/datasets/fkrr035/train-jsonl/aegis_contrast_sft_train.jsonl \
  --output-dir /kaggle/working/aegis-qwen3-qlora-v0
!cat /kaggle/working/aegis-qwen3-qlora-v0/smoke_manifest.json
```

```python
# 4c. Pipeline check (D33, ACCEPTED; one session was approved and used on 2026-12-19; a new run needs a new approval): 3 optimizer steps, saves the adapter,
#     writes pipeline_check_manifest.json. The data hash is checked by the script; a different file is refused.
!CUDA_VISIBLE_DEVICES=0 python Aegis-Core/scripts/train_qlora_sft.py --pipeline-check --confirm-pipeline-check-d33 \
  --expect-train-sha256 6f7b3d5c1290d411fd6cd0e82a0e3c7467f934eeffeafcc1acbdbd386cbb9211 \
  --train /kaggle/input/datasets/fkrr035/aegis-contrast-sft-train-jsonl/aegis_contrast_sft_train.jsonl \
  --output-dir /kaggle/working/aegis-qwen3-pipeline-check
!cat /kaggle/working/aegis-qwen3-pipeline-check/pipeline_check_manifest.json
```

```python
# 5. Training. Do NOT run before the owner declares the Phase 1 gate cleared.
!python Aegis-Core/scripts/train_qlora_sft.py --confirm-phase1-gate-cleared \
  --train /kaggle/input/<your-private-dataset>/contrast_train.jsonl \
  --output-dir /kaggle/working/aegis-qwen3-qlora-v0
```

Exit codes: 0 ok; 2 refused (missing flag, or `--smoke` together with `--dry-run`); 3 data or tokenizer check failed. Output in `--output-dir`: the
LoRA adapter, the tokenizer and `train_manifest.json` (script version, repository commit if available,
library versions, data file sha256, row counts, special token ids, trainable parameters, metrics). The
adapter is not merged into the base model.

Observed on 2026-12-04: `SFTTrainer` refused `nn.DataParallel` with two T4 visible. Script v0.1.1 refuses to start
with any GPU count other than one and writes a failed run's error into the manifest; its attempt to set
`CUDA_VISIBLE_DEVICES=0` itself came too late on Kaggle (2 GPUs were still visible). The smoke run that worked
set it from the shell (`CUDA_VISIBLE_DEVICES=0 python ...`, used in cell 4b). Since v0.1.2 the script limits itself
to one GPU as its first step; that is NOT yet tested on Kaggle without the shell prefix. Anticipated, not observed: fp16 overflow with a non-finite loss (the bake-off
saw the same risk for Qwen3 in fp16; record it and do not silently change dtype), out of memory on the T4
(lower `--max-len`), SFTConfig field renamed in the installed TRL (the script stops and names the field).

## After a run

Record in docs/EXPERIMENTS.md: the manifest, the Kaggle GPU hours used (THREAT_MODEL R10), and what was
evaluated. A training loss curve is not evidence of capability; evaluate the adapter against the base model
with the behaviour and refusal suites before any claim.
