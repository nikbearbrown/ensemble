"""Display-only readings of existing ensemble scores; no model selection or fitting.

Every emitted line has PREFIX, including wrapped continuations. Removing those
lines restores the legacy report. Helpers accept the unrounded report values.
"""
import json
import math
import textwrap

PREFIX = "  > "


class Explanation:
    def __init__(self, out, brief=False):
        self.out, self.brief = out, brief

    def add(self, *paragraphs):
        if not self.brief:
            for paragraph in paragraphs:
                self.out.extend(PREFIX + line for line in textwrap.wrap(str(paragraph), width=92))


def floors(positives, n):
    p = positives / n
    entropy = -sum(q * math.log(q) for q in (p, 1 - p) if q > 0)
    return {"accuracy": max(p, 1 - p), "auc": 0.5,
            "brier": p * (1 - p), "logloss": entropy}


def shares(values, reference):
    result = {}
    for name, value in values.items():
        floor = reference[name]
        gap = (1 - floor) if name in ("auc", "accuracy") else floor
        improvement = value - floor if name in ("auc", "accuracy") else floor - value
        result[name] = improvement / gap if gap else float("nan")
    return result


def cutoff_flag(portions):
    return portions["accuracy"] < 0.5 * portions["auc"]


def sample_guide(g, lo, hi):
    if g <= 0:
        return None
    se = (hi - lo) / (2 * 1.96)
    return se, (1.96 * se / g) ** 2, ((1.96 + 0.84) * se / g) ** 2


def calibration_pattern(bins):
    """Weight observed-minus-predicted by row count, separately on either side of .5."""
    low = [b for b in bins if b[0] < 0.5]
    high = [b for b in bins if b[0] >= 0.5]
    if not low or not high:
        return "mixed", None, None
    def difference(rows):
        return sum(n * (ob - mp) for _, _, n, mp, ob in rows) / sum(b[2] for b in rows)
    dl, dh = difference(low), difference(high)
    pattern = ("squeezed toward the middle (too timid)" if dl < 0 < dh else
               "too extreme (too confident)" if dh < 0 < dl else "mixed")
    return pattern, dl, dh


def group_name(proj):
    """Use the existing profile's source column, without guessing what an ID means."""
    try:
        name = json.loads((proj / "profile.json").read_text()).get("group")
        return f"groups identified by {name!r}" if isinstance(name, str) and name else "groups"
    except (OSError, ValueError, AttributeError):
        return "groups"


def units(d, proj):
    n = len(d.y)
    if d.group is not None:  # Same precedence as bootstrap_gain, even for split=time.
        return len(set(d.group)), group_name(proj)
    if d.cfg["split"] == "time":
        length = max(2, int(round(math.sqrt(n))))
        return math.ceil(n / length), f"blocks of up to {length} consecutive rows in file order"
    return n, "rows"


def holdout_context(d, proj):
    n = len(d.y)
    count, unit = units(d, proj)
    grouping = (f"{n} holdout rows from {count} {unit}." if d.group is not None else
                f"{n} holdout rows; no group IDs supplied. Resampling uses {count} {unit}.")
    lines = [grouping]
    if d.cfg["task"] == "binary":
        pos = int(d.y.sum())
        neg = n - pos
        majority = max(pos, neg)
        label = d.positive_label if pos >= neg else d.negative_label
        lines += [f"Positive means {d.positive_label!r}: {pos} of {n} ({pos / n:.1%}); "
                  f"negative means {d.negative_label!r}: {neg} of {n} ({neg / n:.1%}).",
                  f"A do-nothing model calling every row {label!r} gets {majority} of {n} "
                  f"right ({majority / n:.1%}) and sorts nothing (AUC 0.5).",
                  f"Reference only: constant scores use this holdout's positive rate, {pos}/{n} "
                  f"= {pos / n:.5f}; this is not a model fitted for deployment."]
    return lines


def metric_reading(d, systems):
    """systems contains (name, predictions, existing metric values)."""
    if d.cfg["task"] != "binary":
        meanings = {"rmse": "square root of the average squared prediction error, in target units",
                    "mae": "average absolute prediction error, in target units",
                    "logloss": "average penalty for probability assigned to the true class; "
                               "confident wrong answers cost more",
                    "brier": "average sum across classes of squared probability-minus-truth gaps",
                    "accuracy": "share of rows whose highest-probability class is correct"}
        return [f"{name}: {metric} {value:.5f} is the {meanings[metric]}; "
                + ("higher is better." if metric == "accuracy" else "lower is better.")
                for name, _, values in systems for metric, value in values.items()]
    n, pos = len(d.y), int(d.y.sum())
    majority = max(pos, n - pos)
    reference = floors(pos, n)
    lines = ["Reference system | accuracy | AUC     | Brier   | log loss",
             f"do-nothing       | {reference['accuracy']:.5f}  | 0.50000 | "
             f"{reference['brier']:.5f} | {reference['logloss']:.5f}",
             "AUC (sorting): for a random positive/negative pair, how often the positive scores "
             "higher, counting ties half; chance is 0.5, perfect is 1, with no cutoff.",
             f"Accuracy: share of correct calls; scores >= 0.5 count as {d.positive_label!r} "
             f"(positive), scores below 0.5 as {d.negative_label!r} (negative).",
             "Brier: average squared gap between score and truth (positive=1, negative=0); "
             "lower is better, perfect is 0.",
             "Log loss: average penalty for the probability assigned to the true answer; unlike "
             "Brier, confident wrong scores cost much more. Lower is better, perfect is 0.",
             "How far each system gets from do-nothing to perfect (negative means below the floor):"]
    for name, p, values in systems:
        portions = shares(values, reference)
        correct = round(n * values["accuracy"])
        lines += [f"{name}: AUC {portions['auc']:.0%} of the way "
                  f"({100 * (values['auc'] - 0.5):.1f} of 50 percentage points); "
                  f"accuracy {portions['accuracy']:.0%} (net {correct - majority} of {n - majority} "
                  "possible extra correct calls).",
                  f"{name}: Brier {portions['brier']:.0%} of the way "
                  f"({reference['brier'] - values['brier']:.5f} of {reference['brier']:.5f}); "
                  f"log loss {portions['logloss']:.0%} "
                  f"({reference['logloss'] - values['logloss']:.5f} of {reference['logloss']:.5f})."]
    return lines


def errors(d, systems):
    if d.cfg["task"] != "binary":
        return []
    n, pos = len(d.y), int(d.y.sum())
    reference = floors(pos, n)
    lines = []
    for name, p, values in systems:
        misses = int(((d.y == 1) & (p < 0.5)).sum())
        alarms = int(((d.y == 0) & (p >= 0.5)).sum())
        correct = n - misses - alarms
        lines.append(f"{name} at 0.5: misses (real {d.positive_label!r} called "
                     f"{d.negative_label!r}) {misses} of {pos} ({misses / pos:.1%}); "
                     f"false alarms (real {d.negative_label!r} called {d.positive_label!r}) "
                     f"{alarms} of {n - pos} ({alarms / (n - pos):.1%}); "
                     f"correct {correct} of {n} ({correct / n:.1%}).")
        portions = shares(values, reference)
        if cutoff_flag(portions):
            lines.append(f"{name}: sorting is {portions['auc']:.0%} of the way to perfect, "
                         f"but calls at 0.5 are only {portions['accuracy']:.0%}. The cutoff "
                         "may be misplaced or scores poorly calibrated (scores do not match actual "
                         "rates); an accuracy gap may mainly reflect the cutoff, not sorting.")
    lines += ["The 0.5 cutoff suits equal costs for misses and false alarms only when scores "
              "match actual rates: a score of 0.7 should mean about 7 positives in 10 such rows.",
              "If misses cost more, a lower cutoff can catch more positives at the price of more "
              "false alarms. Choose it on development data, never on these holdout rows."]
    return lines


def decision_metric(metric):
    meanings = {"auc": "AUC, pairwise sorting", "accuracy": "accuracy, the share of correct calls",
                "brier": "Brier, average squared probability error",
                "logloss": "log loss, average penalty for wrong probabilities",
                "rmse": "RMSE, square root of average squared prediction error",
                "mae": "MAE, average absolute prediction error"}
    return (f"The gain above is in {meanings[metric]}, the measure fixed for this decision. "
            + ("Accuracy is reference only and does not decide this verdict."
               if metric in ("auc", "brier", "logloss") else
               "Other displayed measures do not decide this verdict."))


def signed_gain(value):
    return f"{abs(value):.5f} {'worse' if value < 0 else 'better' if value > 0 else '(no change)'}"


def interval_reading(d, proj, g, lo, hi, boot, dev, minimum):
    count, unit = units(d, proj)
    lines = [f"The best estimate is {signed_gain(g)}. The 95% range from {boot} redraws of the "
             f"same data runs from {signed_gain(lo)} to {signed_gain(hi)}; it describes uncertainty "
             "about the gain, not a promise for new data."]
    if d.group is not None:
        lines.append(f"Each redraw keeps whole {unit} together and uses the same rows for both "
                     f"systems. Evidence comes from {count} {unit}, not {len(d.y)} independent rows; "
                     "rows sharing a group may be alike.")
    elif d.cfg["split"] == "time":
        lines.append(f"Each redraw uses the same {count} {unit} for both systems; "
                     "nearby rows stay together. The last block may be shorter.")
    else:
        lines.append(f"Each redraw samples {count} rows with replacement, using identical rows "
                     "for both systems; this treats rows as independent pieces of evidence.")
    relation = "above" if g > minimum else "below" if g < minimum else "equal to"
    lines += [f"Development gain {dev:+.5f} was the earlier comparison used to choose the recipe. "
              + ("Both estimates point toward improvement; agreement is mild reassurance only. "
                 if g > 0 and dev > 0 else "These two looks do not both point toward improvement. ")
              + "It does not narrow the holdout range.",
              f"The best gain estimate {g:+.5f} is {relation} the minimum worth having "
              f"({minimum:.5f}) by {abs(g - minimum):.5f}; the minimum was set before choosing."]
    return lines


def calibration_reading(name, p, error, bins):
    lines = [f"{name}: ECE {error:.4f} is the average absolute gap between each bin's mean score "
             "and positive fraction, weighted by its row count; 0 means those bin averages match, "
             "not that every score is correct."]
    enough = [b for b in bins if b[2] >= 10]
    chosen = enough[:1] + (enough[-1:] if len(enough) > 1 else [])
    for left, right, n, mp, observed in chosen:
        lines.append(f"{name}: bin {left:.1f}-{right:.1f} has {n} rows scored about {mp:.3f}; "
                     f"{round(n * observed)} of {n} were positive ({observed:.1%}).")
    if not enough:
        lines.append(f"{name}: no bin has at least 10 rows, so no endpoint-bin comparison is shown.")
    pattern, low, high = calibration_pattern(bins)
    detail = (f"Row-weighted actual-minus-score gaps: below 0.5 {low:+.3f}, "
              f"at/above 0.5 {high:+.3f}." if low is not None else
              "One side of 0.5 has no bins, so a two-sided pattern cannot be read.")
    lines += [f"{name}: scores are {pattern}. {detail}",
              f"{name}: actual scores range from {min(p):.5f} to {max(p):.5f}; "
              "none fall below or above those values on these rows."]
    return lines


def verdict_reading(verdict, metric, minimum, g=None, lo=None, hi=None, count=None, unit=None):
    if verdict == "NO ENSEMBLE":
        return ["NO ENSEMBLE: the frozen recipe contains 1 model. This reports its score; "
                "no gain from combining models was tested. It does not establish that this "
                "single model is good enough to use."]
    lines = []
    if verdict == "KEEP":
        lines.append(f"KEEP: the observed {metric} gain {g:+.5f} meets the {minimum:.5f} "
                     f"minimum and the range's lower end {lo:+.5f} is above zero. "
                     "The comparison supports the extra models; deployment still needs review.")
    elif verdict == "TOO SMALL":
        lines.append(f"TOO SMALL: the {metric} gain {g:+.5f} is below the {minimum:.5f} "
                     f"minimum, although the range starts above zero ({lo:+.5f}). "
                     "The observed improvement does not meet the chosen bar for extra models.")
    else:
        lines.append(f"NOT SHOWN: this comparison does not establish added value from the ensemble. "
                     f"Its {metric} gain is {signed_gain(g)}, with a range from "
                     f"{signed_gain(lo)} to {signed_gain(hi)}. Extra complexity has not earned "
                     "its place under the fixed decision rule, so the simpler model is the default.")
        guide = sample_guide(g, lo, hi)
        if guide is None:
            lines.append(f"With observed gain {g:+.5f}, more data alone is unlikely to change this "
                         "verdict if that gain persists; extra rows do not create an improvement.")
        else:
            se, k50, k80 = guide
            current = f"the current {count}" if count is not None else "this holdout"
            lines.append(f"Rough sample-size guide from this range: typical estimation error "
                         f"about {se:.4f}. If the true gain stays {g:.5f}, about {k50:.0f}x "
                         f"as many independent {unit} as {current} gives a 50% "
                         f"(coin-flip) chance of a range above zero, and {k80:.0f}x about 80%.")
            lines.append("This is a rough normal-shape approximation assuming comparable new data "
                         "and uncertainty shrinking with the square root of sample size; no "
                         "guarantee, and clearing zero alone does not ensure the minimum gain is met.")
    lines.append("This compares the ensemble with the single model only; it does not establish "
                 "that the single model is good enough to use. Compare with the do-nothing "
                 "reference where shown and check the costs of its errors.")
    return lines


def lock_reading(sha, prior_runs):
    lines = [f"Recipe {sha} was frozen before this scoring step. Freezing prevents this step "
             "from changing its weights; it does not prove the holdout was never used earlier."]
    if prior_runs:
        lines.append(f"The ledger already has {prior_runs} holdout run(s). Reusing these scores "
                     "to choose a recipe spends their independence; use fresh data to confirm changes.")
    else:
        lines.append("The ledger records 0 earlier holdout runs; earlier use outside this ledger "
                     "cannot be ruled out.")
    return lines


def closing():
    return ["Slices and subgroups are kinds of cases: the gain may differ by group, site or class; "
            "this overall score does not measure those differences.",
            "Shifted data means new cases unlike these holdout rows; the measured gain may not carry over.",
            "Serving cost means prediction time, memory and upkeep for the retained models; "
            "a measured gain alone does not establish that those costs are worthwhile.",
            "Do not tweak and rerun the same holdout until the verdict changes: each extra look "
            "makes its answer less trustworthy. Do not switch the deciding measure after seeing results."]
