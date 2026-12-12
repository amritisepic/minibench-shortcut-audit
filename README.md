# MiniBench shortcut audit

A short script that never follows the logic scores **3,000/3,000** on MiniBench, the benchmark behind Sophontic's [Geometric Reasoner 124M](https://github.com/SophonticAI/Geometric-Reasoner-124M). So a perfect MiniBench score is not, by itself, evidence of reasoning.

Check it in a few seconds. It needs only Python 3.9+ and downloads the test set from Sophontic's own repo:

```
python shortcut.py
```

## The shortcut

Here is one real pair from the test set. One word changes and the answer flips from True to False:

> Yelms are tarfs. Tarfs are **spicy**. Every yelm is bitter. Sally is a yelm. True or false: Sally is spicy.
>
> Yelms are tarfs. Tarfs are **not spicy**. Every yelm is bitter. Sally is a yelm. True or false: Sally is spicy.

You are meant to go Sally → yelm → tarf → spicy. You don't have to. Find the sentence that ends in "spicy" and check whether it says "not".

| Puzzle type | What the script reads |
|---|---|
| C1, C2, D1, D3 | The one sentence that ends in the asked word |
| D2 (competing rules) | Of the three sentences that end in the asked word, the one that says "both" |
| C4 (comparisons) | The first person's group, then whether that group is ever on the left of "X are taller than Y" |

It never follows an "is a" chain or a comparison chain.

The same rule also gets 30,000/30,000 on new puzzles from Sophontic's published generator (its five presets, levels 1–5). About 2,500 of those never mention the asked word, and there the script just answers False.

Sophontic's Paper 11 says of the training data that each example "could be answered correctly only by traversing" the chain. We don't have the original training data, but that isn't true of the test set or the published generator. Their own [PRINCIPLES.md](https://github.com/SophonticAI/Geometric-Reasoner-124M/blob/df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60/generators/PRINCIPLES.md) asks the right question: "Can I solve the eval surface without performing the intended operation?" For MiniBench, the answer is yes.

## Does the released model use a shortcut?

The script shows what the benchmark allows, not what the model does. So we edited the puzzles and ran the released model through its own published code.

| Edit | Result |
|---|---|
| None | Right on 480/480 |
| Add a clue about a made-up, unrelated group that **contradicts** the real clue | Right on **416/800 (52%)**; both sides of a pair right in 21/400 |
| Add the same kind of clue, but one that **agrees** with the real clue | Right on 400/400 |
| Add an unrelated sentence on another topic | Right on 320/320 in C1, C2, D1, D3; 40/80 in D2 |
| Delete every "is a" link (C1, D3), so the old answer no longer follows | Gives the old answer on 160/160 |
| Move the person into an unrelated group (C1, D3), so the old answer no longer follows | Gives the old answer on 160/160 |
| C4: ask about two groups in the middle of the chain | Right on 39/64 (61%) |

The contradicting clue cannot change the right answer, because nothing connects that group to the person in the question. Sophontic's own checker confirms the right answer on every puzzle where we added a sentence. The model still drops to about a coin flip.

In the two rows where the old answer no longer follows, Sophontic's checker treats anything that can't be derived as False. By that rule, the model is wrong on half of them (80/160 in each row).

## A second, separately built test

Another Claude agent built its own benchmark of 2,304 prompts. It had found the same shortcut by reading Sophontic's generator, and it designed puzzles where the shortcut and real chain-following give different answers. By its design notes, it fixed the puzzles and pass marks before running the model. It wasn't given the results above.

| Test | Result |
|---|---|
| New puzzles from Sophontic's generator, approximating levels 1–10 | Both sides right in **300/300** pairs |
| Same puzzles with the sentences reordered, or reworded | Right on 150/150 and 150/150 |
| Invented group names and new people | Both sides right in 76/76 pairs |
| The same, plus properties that MiniBench doesn't use | Both sides right in 75/76 pairs |
| Two separate chains end in opposite answers. Only the person's group changes | Both sides right in **0/180** pairs |
| The same, with longer chains than MiniBench uses (14–18 links) | Both sides right in 1/90 pairs |
| One link in the middle of the chain changes | Both sides right in **1/150** pairs |
| A contradicting clue about a group the person isn't in | Both sides right in 11/100 pairs |

Here is a pair from the 0/180 row, with short chains:

> Every zark is not small. Drorks are lurks. Terks are zarks. Each zark is a yirk. Yirks are not kind. Every lurk is hot. Every drork is blue. Every mirk is kind. Lurks are mirks. Every terk is wooden. Max is a **terk**. True or false: Max is not kind.
>
> (the same text) Max is a **drork**. True or false: Max is not kind.

The first is True and the second is False. The model gave the same answer to both sides in all 180 pairs, so changing who the person is made no difference. On the puzzles it was built for, and with new words, it is close to perfect. It fails when the asked word appears in two places and the chain decides which one counts.

Every answer was checked by a separate solver written for this test. Sophontic's checker disagrees with it on 63 of the 2,304, for two reasons we know of: it misreads the singular of some made-up words (such as "lomes"), and it doesn't know the new properties. It agrees on 354 of the 360 two-chain prompts.

The design, including its own list of weaknesses, is in [`blind_benchmark/DESIGN.md`](blind_benchmark/DESIGN.md).

## Do the latent "reasoning" steps matter?

Before answering, the model runs four hidden feedback steps. We interfered with them and left the puzzle alone (240 prompts, all six types):

| Hidden steps | Right answers |
|---|---|
| Normal | 240/240 |
| Skipped | 240/240 |
| Replaced with random noise | 240/240 |
| Swapped with those from the opposite-answer puzzle | 240/240 |

To confirm that the changes really reach the model, `latent_control.py` repeats this on 72 prompts and adds two more:

- **Hidden steps set to zero:** 70/72 right, so zeroing them does a little damage.
- **Puzzle text scrambled, hidden steps kept:** 14/72 right, and most outputs are no longer True or False. Comparing only the True and False scores gives 36/72, with no pair right on both sides.

So on these puzzles, the finished model gets its answer from the puzzle text and barely needs the four steps.

## "If it's that easy, why do the other models fail?"

Sophontic's chain-of-thought GPT-2 scores 739/3,000 and its COCONUT baseline scores 1,814/3,000. Both had less training than the full model. A closer control in Sophontic's Paper 10, with a matched number of training updates, scores 2,716/3,000. The remaining gap shows a model doesn't find the shortcut automatically. It doesn't show that a perfect score needs the chain, because the script gets one without it. A small word-pattern model trained on only 200 of the easier puzzles gets 2,500/3,000, and 3,000/3,000 with one extra feature designed for C4 (`learned_baseline.py`).

## What this does not show

- **It does not show the model can't reason at all.** It covers these puzzles only.
- **The edited puzzles, and the ones it fails in the second test, are probably unlike its training data.** Outside D2, it may never have seen two conflicting clues about the asked word. That could explain why it fails, but it would not show that it follows the chain.
- **The model can only answer True or False here.** When the chain is deleted it has no way to say "can't tell". Those rows mainly show that it doesn't react.
- **The separately built test only approximates levels 6–10.** It estimated how many extra sentences those levels have, and didn't use Sophontic's published ranges.
- **The hidden steps may still have helped during training.** We only tested whether the finished model needs them to answer.
- **The swap test is the weakest of the three.** The hidden vectors of paired puzzles are already nearly the same (they differ by about 11%).
- **MiniBench's social set (SocialBenchMini) was not tested.** Neither was Sophontic's original training data, only their published generator and test set.

## Run everything

`shortcut.py`, `shortcut_checks.py`, and `score_results.py` need only Python. The rest need Sophontic's code, and some need the model.

| Script | What it does | Needs |
|---|---|---|
| `shortcut.py` | The rule, on the 3,000 frozen pairs | nothing |
| `shortcut_checks.py` | A separate rewrite of the rule, plus attempts to break it. Reversing the rule scores 0 | nothing |
| `fresh_puzzles.py` | The rule on 30,000 new puzzles from their generator: 30,000/30,000 | `get_data.py` |
| `learned_baseline.py` | A small word-pattern model trained on as few as 200 easy puzzles | `get_data.py` |
| `altered_puzzles.py` | Runs the released model on the edited puzzles (about an hour on CPU) | `get_data.py --weights` |
| `score_results.py` | Scores the altered-puzzle and hidden-step answers, ours by default | nothing |
| `latent_steps.py` | The hidden-step test (about 25 minutes on CPU) | `get_data.py --weights` |
| `latent_control.py` | Confirms that the hidden-step test works | `get_data.py --weights` |
| `blind_benchmark/build_items.py` | Rebuilds the second benchmark's exact puzzle file | `get_data.py` |
| `blind_benchmark/score.py` | Scores the second benchmark, our recorded answers by default | `build_items.py` |
| `blind_benchmark/run_model.py` | Runs the model on it (about an hour and a half on CPU) | `build_items.py`, `get_data.py --weights` |

```
pip install -r requirements.txt
python get_data.py --weights
```

On `learned_baseline.py`: it scores 3,000/3,000, including levels 6–10 it never trained on, but one of its features was added knowing how C4 puzzles are built. Without that feature it scores 2,500.

Our recorded answers are in `results/` and `blind_benchmark/raw_outputs.jsonl`, without the puzzle text or Sophontic's answer key.

## How this was made

I pasted Sophontic's video and both of their repos into Claude and asked it to audit them adversarially. Claude found the shortcut, wrote these scripts, and ran the tests. A second Claude agent rewrote the rule on its own and tried to break the claim, a third built the second benchmark, and a fourth argued Sophontic's side against this write-up. No outside person has reviewed this, so please run it yourself. If something is wrong, open an issue.

## Credit and license

Sophontic released their weights, test set, generator, and raw outputs, which is what made this check possible. Their papers also openly describe finding shortcuts in their training data, and another generator of theirs (`horn_cwa_owa.py`) already builds puzzles with two chains where only the starting fact changes. Their work keeps its own license and is not copied here, apart from the one example pair above. The scripts download it from their repo at pinned commits.

Test set: Michels, *MiniBench*, from [Geometric-Reasoner-124M](https://github.com/SophonticAI/Geometric-Reasoner-124M) (commit `df9caf5`). Model: release v1.0.0, `sophontic-reasoner-phase4b-step1000`.

The scripts in this repo are under the MIT License.
