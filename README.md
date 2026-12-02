# ensemble

Point it at a data file and describe the problem. It suggests which machine-learning models to build, builds them, and tells you with evidence which to keep and whether combining them beats the best single one. It is a set of skills for Claude, Codex or any coding agent, and a command-line tool, `./ens`.

These are ensembles of predictive models (bagging, boosting, blending, stacking, deep ensembles), not groups of AI agents.

## In short

- `./ens profile` reads your data: the task, the feature types, and warnings about leaks and about how to split. `./ens suggest` proposes a first set of models that differ in kind, says why each is there, and says what to skip. `./ens build` trains them inside proper folds.
- The suggestions are rules of thumb from the shape of the data. The agent, or you, edits the list with what the tool cannot know: the domain, better features, limits on serving.
- An ensemble helps only when competent models make different mistakes. Most that disappoint were not badly combined; they were badly evaluated.
- Each model's predictions are saved as CSV files keyed by row id (`build` writes them; models from any other library can be added by hand). `./ens` checks them, shows whether the models make the same mistakes, compares the best single model with a plain average, a pruned average and learned weights, says which members to keep, locks one recipe, and scores it once on a holdout nothing has touched.
- The answer is **KEEP**, **TOO SMALL**, **NOT SHOWN**, or **NO ENSEMBLE** when the locked recipe is a single model. Anything but KEEP defaults to the single model; this comparison does not establish that it is good enough to deploy.
- You decide the smallest gain worth having (`min_gain`) before any ensemble score exists. The tool will not run without it.

## Get started

```bash
git clone https://github.com/nikbearbrown/ensemble
cd ensemble
./ens help
```

Start from your own data (needs pandas and scikit-learn):

```bash
./ens profile churn.csv --target churned --project churn --group customer_id \
      --describe "Whether a customer cancels within 30 days, from what is known on day 0"
./ens suggest churn          # which models to build, and why: churn/PLAN.md
# set "min_gain" in churn/ensemble.json: the smallest gain that would be worth extra models
./ens build churn            # trains them and writes their predictions
./ens check churn
./ens members churn
./ens blend churn            # which members to keep; locks one recipe
./ens verdict churn          # opens the holdout once
```

[examples/churn-PLAN.md](examples/churn-PLAN.md) is the plan `suggest` wrote for a synthetic churn file.

Or see the evaluation half alone on synthetic predictions:

```bash
./ens demo demo/binary
./ens check demo/binary      # are the files aligned, on one scale, leak-free by fold?
./ens members demo/binary    # each model alone, and whether they make the same mistakes
./ens blend demo/binary      # single vs average vs learned weights; locks one recipe
./ens verdict demo/binary    # opens the holdout once
```

The output of that run is in [examples/demo-binary-record.md](examples/demo-binary-record.md). It ends in NOT SHOWN: learned weights looked 0.009 better in development and 0.006 better on the holdout, with an interval that reaches zero. That is the tool doing its job.

Then open the folder in Claude Code (or another agent) and ask:

> Here are my three churn models. Is it worth ensembling them? Customers repeat across rows, and the probabilities feed a retention budget.

The agent reads [SKILL.md](SKILL.md) and works in this order: the problem and the data; the split; which models to build and why; `min_gain`; build and tune; check, members, blend; one verdict; then slices, shift and cost. To use the skill from any project: `./ens install`.

If you already have trained models and only want them judged:

```bash
./ens new churn --task binary --split group
# set min_gain and purpose in churn/ensemble.json, write the prediction files, then check, members, blend, verdict
```

Needs Python 3.9 or newer and numpy. `profile`, `suggest`, `build` and `demo` also need pandas and scikit-learn. The evaluation commands read CSV, so models from any library can be added.

## How to read the report

`blend` and `verdict` explain their output by default, both in the terminal and in
the fenced report in `RECORD.md`. Every added line starts with two spaces and `> `.
`./ens blend <project> --brief` and `./ens verdict <project> --brief` retain the
original output exactly; filtering with `grep -v '^  > '` removes just the new
lines. Existing metric tables and `VERDICT:` lines are unchanged.

The deciding measure comes from `metric` in `ensemble.json` (binary defaults to
log loss). Positive gain always means improvement, including when lower scores
are better. Accuracy uses scores **at or above 0.5** as positive. The report names
the labels, counts the holdout's groups, and describes what the bootstrap redraws:
whole groups when IDs are supplied, otherwise consecutive blocks for time splits,
otherwise rows. It uses the group column name from `profile.json` when available.

For the supplied AUC example, 175 of 224 rows are positive (78.1%). A constant
model calling everything positive already gets 175 right. Its reference scores
are AUC 0.5, Brier 0.1709 and log loss 0.5253. These use the holdout's own positive
rate; they describe a reference, not a fitted model ready for deployment.

| System | AUC | Accuracy at 0.5 | Sorting: share of gap to perfect | Calls: share of gap to perfect |
|---|---:|---:|---:|---:|
| cnn | 0.90694 | 182/224 (81.25%) | 81% | net 7/49 (14%) |
| ensemble | 0.92023 | 199/224 (88.84%) | 84% | net 24/49 (49%) |

Brier is average squared probability error; log loss penalizes confident wrong
scores more heavily. Relative to their constant-score references, cnn closes 20%
and 15% of those gaps to zero error, and the ensemble closes 30% and 23%.
The cutoff flag fires for cnn because 14% is less than half of 81%; it does not
fire for the ensemble. This suggests reviewing the cutoff or probability accuracy
on development data. It does not choose a cutoff on the holdout.

The deciding AUC gain is **+0.01329**, above the preset 0.01 minimum, but its
95% interval runs from **0.01592 worse to 0.04464 better**. Hence **NOT SHOWN**:
the comparison has not established added value from the extra models. The earlier
development gain of +0.01155 offers mild reassurance, not a narrower holdout range.
The interval gives a rough 5×/11× sample-size guide for approximately 50%/80%
chances of clearing zero, assuming the same true gain and comparable independent
sampling units. It is not a guarantee of KEEP. The example supplies no group IDs;
its group count cannot be inferred from 224 rows.

The ensemble's ECE of 0.1775 is a row-weighted average of gaps between bin mean
scores and observed positive rates. Its lowest eligible bin averages 0.369 with
0 of 12 positives; the highest averages 0.841 with 60 of 60 positives. The
row-weighted pattern is scores squeezed toward the middle (too timid). Actual
score extrema and individual error counts require the raw predictions; the tool
uses those rather than inferring them from this rounded example.

**KEEP** requires observed gain at least `min_gain` and an interval above zero.
**TOO SMALL** has a positive gain and interval but misses the minimum.
**NOT SHOWN** is every other ensemble outcome, including a range entirely below
zero; the unchanged legacy verdict line says “includes zero,” while the new
explanation reports the actual endpoints. **NO ENSEMBLE** reports one locked
model without testing a combination. None certifies deployment readiness.

The size curve reuses development rows for fitting and scoring, so it is
optimistic. Greedy picks allow repeats; a member picked twice in three picks gets
weight 2/3. A lock freezes weights for the next scoring step but cannot certify
that the holdout was never used before; read its ledger warning. Check subgroups,
changed data and serving costs separately. Do not tweak and rerun the holdout or
change the deciding measure after seeing its results.

## What is in the folder

| Path | What |
|---|---|
| [SKILL.md](SKILL.md) | The entry skill: the twelve rules that do not bend, the loop, the commands |
| [skills/choose-models](skills/choose-models/SKILL.md) | From a data file and a problem to a built set of models: split, candidates, what to add by hand |
| [skills/build-ensemble](skills/build-ensemble/SKILL.md) | Eight steps from "what is this for" to the hand-over |
| [skills/review-ensemble](skills/review-ensemble/SKILL.md) | Review someone's ensemble or stacking code, leakage first |
| [docs/rules.md](docs/rules.md) | The 36 rules, with sources and a checklist |
| [docs/file-format.md](docs/file-format.md) | The project folder, `ensemble.json`, and what each command computes |
| [docs/prior-art.md](docs/prior-art.md) | Other people's ensemble skills: what was taken, with credit, and what was not |
| `scripts/ens.py`, `scripts/ens_plan.py`, `ens` | The tool |
| [templates/build_members.py](templates/build_members.py) | The script `suggest` copies into your project: trains the members inside the folds. Yours to edit |
| [templates/make_predictions.py](templates/make_predictions.py) | A smaller scikit-learn example, used by `demo` |
| `tests/` | `python3 -m unittest discover tests` |

## What it does not do

It does not tune models: `build` runs them near their defaults, and tuning the strongest one before trusting a comparison is a step the skill gives the agent. It does not engineer features, fit a non-linear stacker, or serve anything. The suggestions are a starting list, not a search over models. It cannot tell whether a flagged column is really a leak, whether your split matches real use, whether your baseline was tuned fairly, how the result holds on subgroups or shifted data, or whether the gain is worth the serving cost. The skills make the agent check those and say what it did not check.

`./ens lint` matches text patterns in Python files. A hit is a line to read. A clean run is not a pass.

## Licence

MIT. See [LICENSE](LICENSE).
