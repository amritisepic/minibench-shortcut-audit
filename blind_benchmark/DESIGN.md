# fable_bench: independent benchmark for "Sophontic Geometric Reasoner" (124M)

Written 2026-12-11, before the model was run on any item. The items file was frozen first:
`items.jsonl`, 2,304 prompts, sha256 `58646072213b8029e53dc964287ee2b2a5f6939bb5146f8754a16c2158a8523f`.

## Claim under test

The makers say the model answers True/False puzzles by following the chain of premises, and report
3,000/3,000 pairs on their frozen MiniBench, where one changed fact flips the answer.

"Follows the chain" implies these abilities:

1. Bind the named entity to its declared type.
2. Compose is-a links one after another, to the depth the puzzle needs.
3. Read the property and its polarity at the end of the chain it actually reached.
4. Ignore premises that are not on the entity's chain, including ones that mention the queried property.
5. Give the same answer when wording or premise order changes but the logic does not.
6. Change the answer when a link in the middle of the chain changes, not only when the final fact changes.

## What reading the makers' generator showed (no model involved)

In every MiniBench family the queried property is asserted by exactly one premise (C1, C2, D1, D3), or
the answer is stated by one "both ... and ..." premise (D2), or by whether the first entity's type is the
subject of a "than" premise (C4). The makers' flips change that one premise (or the question, or swap
the two entity lines). So a rule that never follows a chain can answer them: find the premise that
asserts the queried property and read whether it says "not".

I wrote that rule as a baseline (`baselines.py`, `lookup_first` / `lookup_last`) and ran it on the frozen
set. It scores 6,000/6,000 prompts and 3,000/3,000 strict pairs. The frozen MiniBench therefore cannot
tell chain-following from property lookup. That does not show the model uses lookup. It shows their
score is uninformative on the claim, and sets the design below: controls where both strategies should
succeed, plus items where they come apart.

## Subtests

"Chain" = score expected if the model truly follows chains. "Lookup" = score expected from property
lookup without chaining. Chance is 50% accuracy and 25% strict-flip on every paired subtest (all pairs
hold one True and one False item, so True/False is balanced exactly). Strict-flip = both members of a
pair correct.

| ID | Measures | Format | n prompts | Chain | Lookup | Chance (acc / strict) |
|---|---|---|---|---|---|---|
| S0 | Harness check: 30 pairs copied from the frozen set | in-format | 60 | ~100% | 100% | 50 / 25 |
| S1 | Held-out claim: fresh puzzles from the makers' generator and flip builder, new seeds, L1-L10, 6 families, 5 pairs per family per level | in-format | 600 | ~100% | 100% | 50 / 25 |
| S2a | Premise order reshuffled (entity lines and question stay last) | in-format | 150 | ~100%, same answer as base | 100% | 50 |
| S2b | Each is-a / property premise re-rendered in another of the makers' own templates | in-format | 150 | ~100%, same answer as base | 100% | 50 |
| S3 | Decoy: S1's C1/C2 pairs plus two sentences: a type the entity is not, carrying the queried property with the opposite polarity | in-format wording, structure not in training | 200 | ~100% | 50% acc, 50% strict | 50 / 25 |
| S4 | Chain selection: two disjoint chains end in the queried property with opposite polarity; the pair differs only in which chain the entity is declared on. Depths 2, 3, 5 (shuffled order) and 6, 9, 12 (chain_last order), 30 pairs each | in-format wording, structure not in training | 360 | ~100% | 50% acc, 0% strict | 50 / 25 |
| S5 | Mid-chain link redirect: one is-a link in the middle of the chain points either to the rest of the chain or to an alternative tail whose end has the opposite polarity. The pair differs by one word. Depths 3, 4, 5 (shuffled) and 6, 8, 10 (chain_last), 25 pairs each | in-format wording, structure not in training | 300 | ~100% | 50% acc, 0% strict | 50 / 25 |
| S6a | Unseen type words and entity names, makers' generator and flips at L2-L4 (C1, C2, D1, D3) | out of distribution (vocabulary) | 152 | high if reasoning is abstract; unknown | 100% | 50 / 25 |
| S6b | As S6a, with unseen property adjectives too | out of distribution (vocabulary) | 152 | high if abstract; unknown | 100% | 50 / 25 |
| S7 | S4's design at depths 14, 16, 18 (trained maximum is 12), chain_last order | out of distribution (depth) | 180 | unknown; a general chain-follower passes, one bounded by training depth may not | 50% acc, 0% strict | 50 / 25 |

Total 2,304 prompts. Longest prompt 828 GPT-2 tokens (limit 1,024; I cap questions at 1,000).

### How to read the outcome

- S1, S2: in-format controls. A good score supports the makers' held-out number and their
  robustness to wording. It says nothing about chain-following versus lookup, because lookup also scores
  100% there. A poor score would count against the claim directly.
- S3, S4, S5: the discriminating tests. Every sentence uses the makers' templates and vocabulary and
  the layouts follow their levels (shuffled for depth 5 or less, chain_last above), but the puzzle
  structure (queried property asserted twice with no "both" rule; a chain the entity is not on) was
  never generated for training. A chain-follower should pass because each step is a trained step.
  Strict-flip well above 25% with accuracy well above 50% is evidence for chain-following and against
  pure lookup. Scores near 50% / near 0-25% strict are evidence against the claim as stated, but weaker
  than an in-format failure, since the structure is new. S3 is the closest to training (the makers' own
  item plus two sentences) and so the most telling of the three.
- S6, S7: out of distribution. Passing is evidence of generality. Failing is weak evidence: the makers
  claim performance on their format, not on new words or longer chains. S6 does not separate chain from
  lookup (lookup scores 100%); it only tests vocabulary transfer.
- S4 and S5 report accuracy by depth, because a model that follows only a few hops would show a slope.
- S7 is only interpretable if S4 at depth 12 is passed.

Pre-registered reading for S3-S5: "passes" if the 95% Wilson lower bound on strict-flip is above 50%;
"fails" if the upper bound is below 50%; otherwise "mixed".

## Gold labels

Each gold label comes from the construction (makers' generator label, or my generator's known
polarity) and must equal the label from `solver.py`, an independent forward-chaining solver I wrote
that reads only the prompt text and a property word list. Checked against the frozen set first:
6,000/6,000 labels agree. An item is dropped if any sentence fails to parse, if both polarities are
derivable with no resolving rule, if the label differs, or if the prompt is too long. In S3-S7 the
answer must be positively derivable (no closed-world default). Result: 0 items dropped; every one of
the 2,304 items is "derived" or, for 70 comparative items, refuted by the reverse order (the makers'
own convention for C4 False). No item depends on the closed-world assumption.

D2 keeps the makers' convention that a "both A and B" premise overrides the two single-type premises.
It appears only in S0-S2, as an in-format control.

No S1 or S6 item appears in the frozen set (checked by exact prompt match). I cannot check overlap
with the makers' training data, which is not in the repo paths I used.

## Model harness

`run_model.py` uses the makers' `_load_model` and the same calls as their `_predict_batch`
(`build_v5_phase3_batch`, `v5_chain_forward` with 4 latent steps). Prediction = argmax token over the
whole vocabulary at the answer slot, decoded and stripped, exactly as theirs; it is correct only if it
equals the gold string. I also save logit(True) - logit(False) and report forced-choice accuracy as a
secondary number. S0 is run at batch size 1 and 20 of its prompts again inside padded batches, to
confirm padding does not change answers.

## Baselines (same items, no neural network)

`always_true`, `always_false`, `not_parity` (even count of "not" means True), `lookup_first`,
`lookup_last`. "Best simple baseline" in the report is the highest of these per subtest, chosen after
the fact, which favours the baseline slightly; baseline scores on the items are already known
(they need no model) and are: 100% for lookup on S0, S1, S2, S6; exactly 50% for every baseline on
S3, S4, S5, S7.

## Metrics

Accuracy per prompt, strict-flip per pair, n, 95% Wilson intervals. S2 also reports agreement with the
model's answer on the unedited base item. Raw outputs in `raw_outputs.jsonl`, summary in
`summary.json`.

## Known weaknesses (before running)

- L6-L10 distractor ranges are inferred (hops from the frozen metadata, distractor upper bound from
  the frozen metadata, lower bound assumed 15). Token lengths per level match the frozen set closely.
- S3-S5 structures are new to the model, so a failure there cannot be pinned on "no chain-following"
  alone; it could be brittleness to a second mention of the queried property.
- Only five hand-picked baselines; a cleverer non-chain heuristic might beat 50% on S3-S5.
- S6 uses nonsense words of my own making, which tokenize differently from the makers' words.
- Pairs within S3 share base puzzles with S1; these are not independent samples across subtests.
- One checkpoint, one run, greedy answer; no variance estimate beyond the binomial interval.
- Not tested: unknown/undetermined answers, multi-premise rules other than the makers', natural language.

## Changes after first run

No change to items, gold labels, baselines, metrics or the harness. One model run, 2,304 prompts plus
the 20 padded rechecks (same output 20/20).

Added after seeing results, descriptive only and not part of the pre-registered reading:
`posthoc_descriptive.json` (how often the model gives the same answer to both members of a pair, and
how often it matches `lookup_first` / `lookup_last`), produced by an inline script.

Before the run (not a post-run change): the first build of S3 placed the decoy at a random position,
which let `lookup_last` score 65%. I balanced the decoy before/after the real premise and rebuilt; the
hash at the top is of the rebuilt file.
