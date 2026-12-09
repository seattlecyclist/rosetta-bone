# Decisions on the December 2026 reassessment

A record of the owner's decisions on the Rosetta Bone reassessment, read from the review page on 2026-12-09 at 04:01 UTC. Each item on that page had Approve, Reject and Clarify controls and an optional note. Notes are copied verbatim.

Totals for the roadmap: 16 approved, 2 rejected, 1 undecided. No decisions were recorded on the recommendations (section 04) or on the individual sources (section 05), so those are listed as undecided.

## Roadmap (section 06)

### Phase 1: Secure

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `rm-sync` | Bring the laptop in line with GitHub | **Approved** |  |
| `rm-backup` | Back up data/ and look for the v10 and v11 corpus | **Approved** |  |
| `rm-publish-adapters` | Publish the v11 and kids adapters | **Approved** |  |

### Phase 2: Measure

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `rm-judge` | Build the judge command | **Approved** |  |
| `rm-checkpoint-sweep` | Score the checkpoints already on disk | **Approved** |  |
| `rm-baselines` | Score two prompted baselines | **Approved** |  |

### Phase 3: Repair

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `rm-dedup` | Deduplicate on story text, not instruction text | **Approved** |  |
| `rm-prompt-match` | Make the inference prompt match training | **Approved** |  |
| `rm-train-config` | Send the real hyperparameters to MLX | **Approved** | What’s this? (asked on the page; approved in the project chat on 2026-12-09 at 04:16 UTC after the answer) |
| `rm-ci` | Add CI for the unit tests | **Rejected** |  |
| `rm-runpod` | Rebase the RunPod training branch | **Approved** |  |

### Phase 4: Enrich and scale

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `rm-pillar-ablation` | Test whether the three pillars matter | **Approved** |  |
| `rm-new-sources` | Ingest the sources you approve in section 05 | **Approved** |  |
| `rm-household` | Write the household-events set | **Approved** |  |
| `rm-scale` | Scale the corpus to 2,000 to 3,000 stories | **Approved** |  |
| `rm-base-model` | Try one newer small base model | **Approved** |  |

### Phase 5: Ship

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `rm-writeup` | Publish the write-up | **Approved** |  |
| `rm-kids-demo` | Build a small kids demo | **Rejected** |  |
| `rm-second-model` | Start a second model in the pack | **Undecided** |  |

## Recommendations and directions (section 04)

The roadmap covers the same ground in more detail, and the roadmap decisions above are the ones to act on.

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `step-secure` | Secure what exists | **Undecided** |  |
| `step-judge` | Build the measuring stick | **Undecided** |  |
| `step-checkpoints` | Spend it on the checkpoints you already have | **Undecided** |  |
| `step-bugs` | Fix the three cheap bugs | **Undecided** |  |
| `step-scale` | Then scale the corpus | **Undecided** |  |
| `dir-writeup` | Direction: Write it up | **Undecided** |  |
| `dir-product` | Direction: Make it usable | **Undecided** |  |
| `dir-platform` | Direction: Grow the pack | **Undecided** |  |

## Candidate sources for new pillars (section 05)

`rm-new-sources` is approved, but it ingests only sources approved here, and none has been decided yet.

### Comic voice

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `src-three-men` | Three Men in a Boat, Jerome K. Jerome (Gutenberg 308) | **Undecided** |  |
| `src-diary-nobody` | The Diary of a Nobody, George and Weedon Grossmith (Gutenberg 1026) | **Undecided** |  |
| `src-wodehouse-mixer` | The Man with Two Left Feet, P. G. Wodehouse (Gutenberg 7471) | **Undecided** |  |
| `src-ohenry-yellow-dog` | The Four Million, O. Henry (Gutenberg 2776) | **Undecided** |  |
| `src-kipling` | Thy Servant a Dog, Rudyard Kipling (1930) | **Undecided** |  |

### Real owner anecdotes

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `src-spectator` | Dog Stories from the "Spectator" (Gutenberg 31847) | **Undecided** |  |
| `src-jesse` | Anecdotes of Dogs, Edward Jesse (Gutenberg 26500) | **Undecided** |  |
| `src-own-anecdotes` | Your own and friends' dog stories | **Undecided** |  |

### Body language and vocalisation

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `src-comm-dogs` | Communication in Dogs (Animals, 2018, PMC6116041) | **Undecided** |  |
| `src-darwin` | The Expression of the Emotions in Man and Animals, Charles Darwin (Gutenberg 1227) | **Undecided** |  |
| `src-epmc-body` | A third Europe PMC query for communication and signalling papers | **Undecided** |  |

### Dog cognition

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `src-how-dogs-perceive` | How Dogs Perceive Humans (Frontiers in Psychology, 2020, PMC7772310) | **Undecided** |  |
| `src-epmc-cognition` | A fourth Europe PMC query for cognition papers | **Undecided** |  |

### Breed temperament

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `src-leighton` | Dogs and All About Them, Robert Leighton (Gutenberg 10991) | **Undecided** |  |
| `src-wikipedia-breeds` | Wikipedia breed articles | **Undecided** |  |
| `src-akc` | AKC breed data scraped to GitHub | **Undecided** |  |

### Human-side reality

| Id | Item | Decision | Note |
| --- | --- | --- | --- |
| `src-household-set` | A self-written set of household events | **Undecided** |  |
| `src-proscript` | proScript (Allen AI) | **Undecided** |  |
| `src-virtualhome` | VirtualHome activity programs | **Undecided** |  |

## Cloud training budget on Northflank (section 07)

Added to the review page on 2026-12-09 at 04:42 UTC. All costs are estimates made before any cloud run was timed (A100 80GB at about $2.20 an hour all-in, about 0.6 GPU hours per run on the 314-story corpus). The calibration run exists to replace them with a measurement, and the other lines are to be re-priced from it.

| Id | Item | Runs | Estimate | Decision | Note |
| --- | --- | --- | --- | --- | --- |
| `nf-calibrate` | One timed run that reproduces v11 | 1 | ~$4 | **Approved** | Approved in the project chat on 2026-12-09 at 04:46 UTC: "I approve the $4 calibration run. Approved! Start now" |
| `nf-seeds` | Repeat runs to measure the noise | 10 | ~$31 | **Undecided** |  |
| `nf-sweep` | Hyperparameter sweep, 24 runs side by side | 24 | ~$93 | **Undecided** |  |
| `nf-ablations` | Four corpus variants, three runs each | 12 | ~$54 | **Undecided** |  |
| `nf-scale` | The 2,500-story corpus, with a learning curve | 8 | ~$100 | **Undecided** | About $60 of this is the generation cost already approved as `rm-scale`. |
| `nf-base-models` | Four other base models | 8 | ~$43 | **Undecided** |  |
| `nf-scale-10k` | A 10,000-story corpus | 3 | ~$281 | **Undecided** |  |

## Open points

- `rm-train-config` was first marked Clarify, then approved. It should land before `rm-scale`.
- `rm-second-model` is undecided. The roadmap holds it until the baseline results are in.
- `rm-new-sources` cannot start until at least one source in section 05 is approved.
- Only `nf-calibrate` is approved for cloud spending. No other paid Northflank run may start until its line is approved.
