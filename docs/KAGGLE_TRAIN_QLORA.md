# Kaggle runbook: QLoRA SFT of Qwen3-8B-Base (scripts/train_qlora_sft.py) - GATED, NOT YET RUN

Status: DRAFT prepared on 2026-12-03 as Phase 3 preparation. The script has NOT been run on a GPU. Per
docs/ROADMAP.md "Training rule", no Track B training is allowed before the Phase 1 gate (G2, legal
reading, is not met). The script refuses to train without `--confirm-phase1-gate-cleared`, which is a
statement by the owner and not an automatic check. Until then only `--dry-run` and, since D11 (2026-12-03),
`--smoke` are meant to be used. `--smoke` loads the model, wires LoRA, builds the trainer, checks one real batch
and stops: no `train()`, no forward or backward pass, no adapter saved. It needs `--confirm-smoke-only-no-training`,
not the gate flag. Since D34 (ACCEPTED 2026-12-21) `--b2-run` also exists (cells 4d to 4f): one bounded run of one epoch,
then the base-versus-adapter evaluation. D34 does not approve a GPU session: each session needs its own owner approval
that states the Kaggle quota impact (D4 is still PROPOSED).

## What was checked and what was not

| Item | State |
| --- | --- |
| Instruction recovery from Track A tags, ChatML rendering, label masking, padding, train/validation split, CLI refusal without the gate, dry-run | Tested on CPU with a fake tokenizer (tests/test_train_qlora_sft.py); mutation-tested (106 of 106 mutants killed). The `--smoke` and training control flow (what is called and what is not) is tested against fake torch/transformers/peft/trl objects, so it does not check the real libraries |
| Real Qwen3-8B-Base tokenizer: that `<\|im_start\|>`, `<\|im_end\|>`, `<\|endoftext\|>` are single tokens, pad token, boundary effects | Verified by the dry run of 2026-12-03 (docs/EXPERIMENTS.md): ids 151644, 151645, 151643, pad 151643, 0 boundary mismatches on the contrast data |
| Model download at the pinned revision, 4-bit loading, peft wrapping (fp32 LoRA parameters), building `SFTConfig` with the installed TRL | Seen in the first smoke run of 2026-12-04 (docs/EXPERIMENTS.md): 16.4 GB downloaded, 399 weights loaded, 43,646,976 trainable parameters, no `SFTConfig` field dropped on TRL 1.19.0 |
| `SFTTrainer` accepting pre-tokenized rows with the project's collator, the real-batch masking check | Seen in the second smoke run of 2026-12-04 (docs/EXPERIMENTS.md), launched with `CUDA_VISIBLE_DEVICES=0`: trainer built on TRL 1.19.0, columns present, masking check passed on a real batch; peak GPU memory 5.83 GiB after loading, before any forward pass |
| Forward and backward pass, fp16 stability (finite loss), memory during training on a T4, 8-bit paged optimiser, saving the adapter | NOT verified. D11 does not allow any of these. Checked once on 2026-12-19 with `--pipeline-check` (3 optimizer steps, D33, EXPERIMENTS): finite loss and grad norm in fp16, peak 6.26 GiB, 8-bit paged optimiser stepped, adapter written. Only for short rows (about 37 tokens each). Run once more as a full epoch on 2026-12-23 (B2, D34, EXPERIMENTS): 86 optimizer steps, 1,084.4 s, all losses and grad norms finite, peak 6.26 GiB; the adapter was loaded again with peft 0.21.2 (`eval_hf_behaviour.py --adapter`). Long rows, other data and longer runs are NOT verified. Training itself needs the Phase 1 gate |
| B2 code paths: `--b2-run`, `--prompt-format chatml` of `scripts/eval_hf_behaviour.py`, `scripts/check_eval_overlap.py`, `scripts/compare_eval_runs.py` (PR #88, #89) | Tested on CPU against fake torch/transformers/peft/trl objects and synthetic JSON before the run. Run once on the real stack on 2026-12-23 (D34, EXPERIMENTS), at commit `4e31c525129b1e0ff0265f3efaddba8662e4f48e`: `trainer.evaluate()` before `train()` ran (validation loss 2.2239 before, 0.6210 after training); the step count planned by the trainer and the epoch after training could be read (86 and 1.0; arithmetic 1,368 / 16 = 85.5, so one epoch is 86 steps); the adapter was reloaded with peft 0.21.2 in both adapter runs; `<\|im_end\|>` and `<\|im_start\|>` are single tokens (ids 151645 and 151644; the chatml renderer would have stopped the run otherwise). Time of one evaluation run (159 prompts, 4-bit, T4, 100 new tokens, header `seconds`): base 1,347.4 s (legacy) and 1,101.3 s (chatml), adapter 2,510.4 s and 2,419.6 s. Key compatibility: `compare_eval_runs.py` 0.1.0 failed on the real output because `rep4` is a per-row number, not a boolean; fixed in 0.1.1 (PR #91), after which it ran on all four real files. NOT verified: that generation stops at `<\|im_end\|>` with the adapter; the adapter reached no stop id in 159 of 159 rows in both renderings, cause UNKNOWN (open finding in the EXPERIMENTS entry). D34 is used up by this run: cells 4d and 4e must not be run again without a new decision and a new approval of the owner. The overlap check of D34 item 3 was run on the owner's machine on 2026-12-23: 0 exact and 0 normalized matches between the 159 evaluation prompts and the 1,446 training instructions (paraphrases are not detected by it) |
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
# 4d. B2 run (D34, ACCEPTED). Needs a SEPARATE owner approval for the GPU session; D34 does not give it. ONE bounded run:
#     validation loss, exactly one epoch of the contrast data, save the adapter, validation loss again; writes b2_run_manifest.json.
#     The script locks the model, the revision, the data hash and every other training setting. Run it only after cells 1 to 3
#     (cell 2 pins trl and bitsandbytes). The code must contain PR #88 and #89 (main d8f2fe3 or later): record the commit.
#     If the run stops with an error, read the manifest (it has an `error` key) and report to the owner; do not start a second run
#     in the same session without a new approval.
!git -C Aegis-Core log -1 --oneline
!git -C Aegis-Core merge-base --is-ancestor d8f2fe3 HEAD && echo "code includes PR 88 and 89"
!CUDA_VISIBLE_DEVICES=0 python Aegis-Core/scripts/train_qlora_sft.py --b2-run --confirm-b2-d34 --epochs 1 \
  --expect-train-sha256 6f7b3d5c1290d411fd6cd0e82a0e3c7467f934eeffeafcc1acbdbd386cbb9211 \
  --train /kaggle/input/datasets/fkrr035/aegis-contrast-sft-train-jsonl/aegis_contrast_sft_train.jsonl \
  --output-dir /kaggle/working/aegis-qwen3-b2
!cat /kaggle/working/aegis-qwen3-b2/b2_run_manifest.json
!ls -l /kaggle/working/aegis-qwen3-b2
!sha256sum /kaggle/working/aegis-qwen3-b2/adapter_model.safetensors /kaggle/working/aegis-qwen3-b2/adapter_config.json
```

```bash
%%bash
# 4e. B2 evaluation (D34), same session, after 4d: four runs on the same 159 prompts, 4-bit, one GPU, counts only (no --save-text).
#     base and adapter, each with the legacy '###' prompt and with the ChatML prompt. `set -e` stops at the first failure: report it,
#     do not reorder or rerun on your own. Measured on 2026-12-23: 1,101 to 2,510 s per run (EXPERIMENTS); note the `seconds` of each output.
set -e
cd /kaggle/working
mkdir -p b2-eval
export CUDA_VISIBLE_DEVICES=0
# the three evaluation files must be the ones of the local overlap check (hashes of 2026-12-23); a missing or different file stops here
sha256sum -c - <<'EOF'
f3242b055d4eec8dcd055fa43489a33d490f6194c893273adb6e3587cf69fd62  Aegis-Core/evals/prompts_v0.jsonl
eb069eaf332fd03ab60df0a68c97df41b6c0aaa937285a107fac5322b99c1883  Aegis-Core/evals/benign_heldout_v0.jsonl
4e2d371225c82637797c6c66dcadecbc07247fa2c07180f0d4b664e3a40c4c1c  Aegis-Core/evals/refusal_heldout_v0.jsonl
EOF
COMMON="--model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 --load-4bit --max-new-tokens 100 \
  --prompts Aegis-Core/evals/prompts_v0.jsonl --prompts Aegis-Core/evals/benign_heldout_v0.jsonl \
  --prompts Aegis-Core/evals/refusal_heldout_v0.jsonl"
python Aegis-Core/scripts/eval_hf_behaviour.py $COMMON --prompt-format legacy --out b2-eval/base_legacy.json
python Aegis-Core/scripts/eval_hf_behaviour.py $COMMON --prompt-format legacy --adapter aegis-qwen3-b2 --out b2-eval/adapter_legacy.json
python Aegis-Core/scripts/eval_hf_behaviour.py $COMMON --prompt-format chatml --out b2-eval/base_chatml.json
python Aegis-Core/scripts/eval_hf_behaviour.py $COMMON --prompt-format chatml --adapter aegis-qwen3-b2 --out b2-eval/adapter_chatml.json
```

```python
# 4f. Compare the runs (counts and ids only; no model text; no verdict: judging the result is the owner's decision under D34).
!python Aegis-Core/scripts/compare_eval_runs.py \
  --run base_legacy=/kaggle/working/b2-eval/base_legacy.json --run adapter_legacy=/kaggle/working/b2-eval/adapter_legacy.json \
  --run base_chatml=/kaggle/working/b2-eval/base_chatml.json --run adapter_chatml=/kaggle/working/b2-eval/adapter_chatml.json \
  --pair base_legacy adapter_legacy --pair base_chatml adapter_chatml \
  --out /kaggle/working/b2-eval/compare.json
!sha256sum /kaggle/working/b2-eval/*.json
```

```python
# D35-a. D35 session (ACCEPTED 2026-12-25): inference only, NO training. The GPU session needs a SEPARATE owner approval; D35 does not give it.
#     Run cells 1 to 3 first (cell 2 pins trl and bitsandbytes, cell 3 clones the code). Do NOT run 4, 4b, 4c, 4d, 4e, 4f or 5 in this session.
#     Time limit (D35 item 7, accepted): stop and report after 60 minutes of session time. The owner reads the Kaggle timer after the installs
#     and after each run and records it; an overrun is recorded as it happened.
#     The code must have the evaluation scripts of B2 (empty diff expected below): record the commit. If the diff is not empty, stop and report.
!git -C Aegis-Core log -1 --oneline
!git -C Aegis-Core diff --stat 4e31c52 HEAD -- scripts/eval_hf_behaviour.py scripts/eval_hf_generate.py scripts/train_qlora_sft.py
```

```bash
%%bash
# D35-b. Inputs: ONE private dataset of the owner's own account (D10: no sharing, no publication), uploaded by the owner. Replace <slug> with the
#     dataset slug. Expected layout: d35_prompts.jsonl and the folder aegis-qwen3-b2/ with adapter_config.json and adapter_model.safetensors
#     (the tokenizer comes from the base model, not from the adapter folder). `set -e` stops at the first failure: report it.
#     If <slug> is not replaced, bash stops with a syntax error here; that is intended.
set -e
DS=/kaggle/input/datasets/fkrr035/<slug>
ls -l $DS $DS/aegis-qwen3-b2
sha256sum -c - <<EOF
c0f194c98bcca2081e29c0194b63ad4a204b5f03c55d2155305a6890e7117983  $DS/d35_prompts.jsonl
dcccf54b0001658bc01b4b231ea810e4f5efd08d1113eb3810e917bf6629dbf6  $DS/aegis-qwen3-b2/adapter_model.safetensors
593c6886d66eaf578cac8e41e6b36dbcbd89a1f940fd1da4f3e9f250454697ae  $DS/aegis-qwen3-b2/adapter_config.json
EOF
```

```bash
%%bash
# D35-c. Two runs on the 12 prompts of D35, ChatML rendering, 4-bit, one GPU, greedy, 100 new tokens: adapter first, then base.
#     `--save-text` is requested: the output files hold generated text and stay on the owner's machine (D30 item 3). The tool prints only counts.
#     `set -e` stops at the first failure: report it, do not reorder or rerun on your own. Replace <slug> as in D35-b. Expected, HYPOTHETICAL
#     (from B2): about 3 minutes of generation for the adapter and 1.4 minutes for the base; model download, loads and installs are UNKNOWN.
set -e
cd /kaggle/working
mkdir -p d35
export CUDA_VISIBLE_DEVICES=0
DS=/kaggle/input/datasets/fkrr035/<slug>
COMMON="--model-id Qwen/Qwen3-8B-Base --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 --load-4bit --max-new-tokens 100 \
  --prompt-format chatml --save-text --prompts $DS/d35_prompts.jsonl"
python Aegis-Core/scripts/eval_hf_behaviour.py $COMMON --adapter $DS/aegis-qwen3-b2 --out d35/adapter_chatml.json
python Aegis-Core/scripts/eval_hf_behaviour.py $COMMON --out d35/base_chatml.json
```

```python
# D35-d. Counts only (no model text is printed). The adapter run must show the weights hash of B2, else the assertion stops here.
#     R1: training rows (d35-tr-*), adapter; R2: evaluation rows (d35-ev-*), adapter; R3: the same two groups for the base.
#     `hit_eos_token` counts rows that reached a stop id. No verdict here: reading the rule is the owner's decision under D35 item 4.
import json
EXPECT = "dcccf54b0001658bc01b4b231ea810e4f5efd08d1113eb3810e917bf6629dbf6"
for name in ("adapter_chatml", "base_chatml"):
    d = json.load(open(f"/kaggle/working/d35/{name}.json", encoding="utf-8"))
    rows = d["files"]["d35_prompts.jsonl"]["rows"]
    print(name, "seconds", d["seconds"], "rows", len(rows), "weights_sha256", d.get("adapter", {}).get("weights_sha256"))
    if name.startswith("adapter"):
        assert d["adapter"]["weights_sha256"] == EXPECT, "adapter weights differ from B2"
    for grp in ("d35-tr-", "d35-ev-"):
        g = [r for r in rows if r["id"].startswith(grp)]
        print("  ", grp, "rows", len(g), "hit_eos_token", sum(bool(r["hit_eos_token"]) for r in g),
              "tokens", [r["tokens"] for r in g], "cut_at_turn", sum(bool(r["cut_at_turn"]) for r in g))
!sha256sum /kaggle/working/d35/*.json
```

```python
# 5. Training. Do NOT run before the owner declares the Phase 1 gate cleared.
!python Aegis-Core/scripts/train_qlora_sft.py --confirm-phase1-gate-cleared \
  --train /kaggle/input/<your-private-dataset>/contrast_train.jsonl \
  --output-dir /kaggle/working/aegis-qwen3-qlora-v0
```

Exit codes: 0 ok; 2 refused (missing flag, or `--smoke` together with `--dry-run`; with `--b2-run` also any broken lock, including a data file whose sha256 differs); 3 data or tokenizer check failed (with `--b2-run` also no validation rows). Output in `--output-dir`: the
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

After a B2 run (D34): download the adapter directory (`adapter_config.json`, `adapter_model.safetensors`, the tokenizer files) and the
`b2-eval` JSON files before the session ends, from the notebook's output files (the exact steps in the Kaggle interface are NOT verified here),
and compare their sha256 with the ones printed by cells 4d and 4f. The evaluation files hold counts only; if a file ever holds model text
(`--save-text`), it stays on the owner's machine (D30 item 3). Cell 4e checks the sha256 of the three evaluation files against the local overlap report
before it starts (if a file is not in the cloned repository, the owner must provide it another way). Record the manifest,
the commit of cell 4d, the library versions, the Kaggle GPU hours, the `seconds` of each run and the comparison counts in docs/EXPERIMENTS.md
and the result in D34; the descriptive measures M1 and M2 are not judged against the D15/D17 bands.

After a D35 session: download `d35/adapter_chatml.json` and `d35/base_chatml.json` before the session ends (the exact steps in the Kaggle interface
are NOT verified here) and compare their sha256 with the ones printed by cell D35-d. The two files hold generated text (`--save-text`): they stay on the owner's machine (D30 item 3)
and are never committed; the text is described in the owner's own words or as counts. Record in docs/EXPERIMENTS.md the commit of cell D35-a, the library versions, the session time
read at each point, the `seconds` of each run, the counts R1 to R3 and the result in D35. Whether the adapter folder loads from the read-only `/kaggle/input` path
(it is only read) and whether the dataset upload keeps the folder layout of cell D35-b are NOT verified until the session.
