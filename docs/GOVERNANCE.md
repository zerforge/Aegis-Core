# Research and Engineering Governance
Universal rules apply. Project thresholds and gates come only
from the owner, DECISIONS, or ROADMAP.

## Sequencing
Foundation-first orders new capability work. It never delays or
excuses bugs, security issues, data integrity, reliability, or
required maintenance.

## Gates and records
Check the current gate before any training-related action.
Changing decisions, gates, criteria, or experiment records needs
explicit owner authorization. Append corrections; keep history.

## Model and PyTorch validation (apply what a change affects)
- Shapes; context overflow
- Causality: altering future tokens leaves earlier logits equal
- Finite logits, loss, gradients, including mixed precision
- ignore_index and padding; loss against a manual reference;
  SFT supervises response tokens only
- Intended parameters receive gradients; frozen ones do not
- Parameter count per config; weights stay tied after load/step
- Seeded init; optimizer groups, decay, clipping
- LR schedule endpoints; reject invalid flags (min_lr > lr)
State tolerances in each test.

## Tokenizer
Round-trip (Indonesian, English, emoji, edge bytes); special
token IDs; deterministic save/load; vocab matches model;
checkpoints and token data bound to tokenizer hash.

## Data
Record source, revision, license, privacy notes, filters, split
rule, hashes. Check exact and near duplicates, cross-split
prompt conflicts, benchmark overlap. Paraphrase leakage needs
separate treatment. Never silently modify or delete data.
Keep non-redistributable benchmarks out of the repo.

## Training and checkpoints
Compare resume with an uninterrupted run: model, optimizer,
scheduler, scaler, RNG, data position, step. Record checkpoint
hashes; explain any re-saved file or mark it unexplained.
Pin external model revisions and library versions.

## Experiment record (required for any reported result)
Commit (note rewritten hashes), command, environment, hardware,
model/training/eval config, data and tokenizer versions and
hashes, model revision, seed, artifact hashes, results,
deviations, limits. Unrecorded fields are UNKNOWN.
EXACT: bit-identical reproduction demonstrated.
APPROXIMATE: within a tolerance declared beforehand.

## Evaluation
Predeclare metric, baseline, threshold, exclusions. Compare on
identical eval data, windowing, and tokenizer. Use multiple
seeds where affordable, paired intervals where possible, and
correct for position bias in multiple choice. Label post-hoc
analysis. Isolate one factor before claiming cause.

## Claims: report separately
Training loss; held-out loss; task performance; generalization
to unseen sources or forms; robustness (rephrased, adversarial,
multi-turn); instruction following, including over-refusal;
human evaluation (raters, blinding).
Loss, perplexity, or size alone never shows greater capability.

## Security and ownership
Protect credentials, user data, datasets, checkpoints. Load
checkpoints from trusted sources, weights-only where supported.
No remote model code without review and approval. Model output
never executes unreviewed. Keep licenses and notices. No AI
co-author or session URLs in new commits; never rewrite history
to remove old ones without approval.
