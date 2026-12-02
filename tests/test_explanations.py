"""Report contracts and interpretation of the supplied aggregate worked example.

Legacy snapshots were captured from ens.py before adding explanations. Integration
tests create synthetic projects only; no real holdout or ledger is opened.
"""
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_ens import ens, make, np, run, write
import ens_explain as ex

FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLE = json.loads((FIXTURES / "worked-example.json").read_text())


def example_summary():
    """Only show facts derivable from the supplied aggregates; no invented row data."""
    f = EXAMPLE
    d = SimpleNamespace(y=np.r_[np.ones(f['positives']), np.zeros(f['rows'] - f['positives'])],
                        cfg={"task": "binary"}, positive_label="positive", negative_label="negative")
    out = []
    note = ex.Explanation(out)
    note.add("Supplied example: 224 rows, 175 positive and 49 negative. Group IDs and the number "
             "of resampling units were not supplied; no group count is inferred here.")
    note.add(*ex.metric_reading(d, [(name, None, values) for name, values in f['scores'].items()]))
    note.add(ex.decision_metric("auc"))
    note.add(*ex.verdict_reading(f['verdict'], "auc", f['min_gain'], f['gain'], f['lo'], f['hi'],
                                None, "resampling units"))
    pattern, low, high = ex.calibration_pattern(f['bins'])
    note.add(f"Ensemble: scores are {pattern}; row-weighted actual-minus-score gaps "
             f"below 0.5 {low:+.3f}, at/above 0.5 {high:+.3f}.")
    return "\n".join(out) + "\n"


class Arithmetic(unittest.TestCase):
    def test_floors(self):
        f = ex.floors(175, 224)
        self.assertEqual(f['accuracy'], .78125)
        self.assertEqual(f['auc'], .5)
        self.assertAlmostEqual(f['brier'], .1709, places=4)
        self.assertAlmostEqual(f['logloss'], .5253, places=4)
        self.assertEqual(f, ex.floors(49, 224))
        self.assertEqual(ex.floors(0, 10)['logloss'], 0)

    def test_gap_shares_and_cutoff_flag(self):
        ref = ex.floors(175, 224)
        baseline, ensemble = [ex.shares(v, ref) for v in EXAMPLE['scores'].values()]
        for metric, expected in {'auc': .81, 'accuracy': .14, 'brier': .20, 'logloss': .15}.items():
            self.assertAlmostEqual(baseline[metric], expected, delta=.005)
        for metric, expected in {'auc': .84, 'accuracy': .49, 'brier': .30, 'logloss': .23}.items():
            self.assertAlmostEqual(ensemble[metric], expected, delta=.005)
        self.assertTrue(ex.cutoff_flag(baseline))
        self.assertFalse(ex.cutoff_flag(ensemble))
        self.assertFalse(ex.cutoff_flag({'auc': .8, 'accuracy': .4}))
        self.assertLess(ex.shares({'auc': .4}, ref)['auc'], 0)
        self.assertTrue(math.isnan(ex.shares({'accuracy': 1}, ex.floors(1, 1))['accuracy']))

    def test_sample_guide(self):
        se, k50, k80 = ex.sample_guide(.01329, -.01592, .04464)
        self.assertAlmostEqual(se, .0154, places=4)
        self.assertEqual((round(k50), round(k80)), (5, 11))
        self.assertIsNone(ex.sample_guide(0, -.02, .01))
        self.assertIsNone(ex.sample_guide(-.01, -.02, .01))
        for g in (0, -.01):
            text = ' '.join(ex.verdict_reading('NOT SHOWN', 'auc', .01, g, -.02, .01, 20, 'groups'))
            self.assertIn('more data alone is unlikely', text)
            self.assertNotIn('sample-size guide', text)

    def test_calibration_patterns_weight_rows_and_handle_missing_halves(self):
        self.assertIn('too timid', ex.calibration_pattern(EXAMPLE['bins'])[0])
        self.assertIn('too confident', ex.calibration_pattern([
            (.1, .2, 20, .15, .3), (.8, .9, 30, .85, .7)])[0])
        # Counts reverse the unweighted reading on the lower half.
        bins = [(.1, .2, 100, .15, 0), (.3, .4, 1, .35, 1), (.8, .9, 30, .85, 1)]
        self.assertIn('too timid', ex.calibration_pattern(bins)[0])
        for bins in ([], EXAMPLE['bins'][2:], [(.1, .2, 10, .15, .2), (.8, .9, 10, .85, .9)]):
            self.assertEqual(ex.calibration_pattern(bins)[0], 'mixed')

    def test_bin_counts_and_actual_range(self):
        p = np.array([.315, .899])
        text = ' '.join(ex.calibration_reading('ensemble', p, .1775, EXAMPLE['bins']))
        self.assertIn('0 of 12', text)
        self.assertIn('60 of 60', text)
        self.assertIn('0.31500 to 0.89900', text)
        self.assertIn('0.1775', text)
        self.assertIn('no bin has at least 10', ' '.join(ex.calibration_reading(
            'small', p, .1, [(.3, .4, 9, .32, .5)])))

    def test_actual_errors_and_cutoff_equality(self):
        d = SimpleNamespace(y=np.array([1., 1, 1, 0, 0]), cfg={'task': 'binary'},
                            positive_label='case', negative_label='clear')
        p = np.array([.5, .2, .9, .5, .1])
        scores = {m: ens.score(m, 'binary', d.y, p) for m in ens.METRICS['binary']}
        text = ' '.join(ex.errors(d, [('model', p, scores)]))
        self.assertIn("real 'case' called 'clear') 1 of 3 (33.3%)", text)
        self.assertIn("real 'clear' called 'case') 1 of 2 (50.0%)", text)
        self.assertIn('correct 3 of 5 (60.0%)', text)

    def test_all_verdict_explanations_and_negative_interval(self):
        for verdict, g, lo, hi in [('KEEP', .02, .01, .03), ('TOO SMALL', .005, .001, .009),
                                    ('NOT SHOWN', -.02, -.03, -.01)]:
            text = ' '.join(ex.verdict_reading(verdict, 'auc', .01, g, lo, hi, 12, 'groups'))
            self.assertIn(verdict, text)
            self.assertIn('single model is good enough', text)
            self.assertNotIn('invalid', text)
            self.assertNotIn('statistically significant', text)
            if g < 0:
                self.assertIn('0.03000 worse to 0.01000 worse', text)
        self.assertIn('no gain', ' '.join(ex.verdict_reading('NO ENSEMBLE', 'auc', .01)))

    def test_metric_is_named_and_accuracy_can_decide(self):
        self.assertIn('reference only', ex.decision_metric('auc'))
        self.assertNotIn('reference only', ex.decision_metric('accuracy'))
        for metric in ('logloss', 'brier', 'rmse', 'mae'):
            self.assertIn('fixed for this decision', ex.decision_metric(metric))

    def test_worked_example_golden(self):
        self.assertEqual(example_summary(), (FIXTURES / 'worked-example-explanations.txt').read_text())


class OutputContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def assert_prefix_contract(self, detailed, brief):
        self.assertEqual(''.join(line for line in detailed.splitlines(keepends=True)
                                 if not line.startswith(ex.PREFIX)), brief)
        added = [line for line in detailed.splitlines() if line.startswith(ex.PREFIX)]
        self.assertTrue(added)
        self.assertTrue(all(len(line) <= 96 for line in added))
        self.assertNotIn('invalid', '\n'.join(added))
        self.assertNotIn('statistically significant', '\n'.join(added))

    def test_brief_matches_frozen_old_output_and_default_filters_to_it(self):
        # Original code generated the snapshots with this fixed synthetic input.
        proj = make(self.tmp.name, n=120, seed=42)
        original = Path(self.tmp.name) / 'pristine'
        shutil.copytree(proj, original)
        code, brief_blend = run('blend', str(proj), '--method', 'mean', '--brief')
        self.assertEqual(code, 0)
        self.assertEqual(brief_blend, (FIXTURES / 'legacy-blend.txt').read_text())
        original_lock = (proj / 'ensemble.lock.json').read_bytes()
        code, brief_verdict = run('verdict', str(proj), '--boot', '200', '--brief')
        self.assertEqual(code, 0)
        self.assertEqual(brief_verdict, (FIXTURES / 'legacy-verdict.txt').read_text())
        original_ledger = (proj / 'holdout-ledger.json').read_bytes()
        shutil.rmtree(proj)
        shutil.copytree(original, proj)
        _, detailed_blend = run('blend', str(proj), '--method', 'mean')
        self.assertEqual((proj / 'ensemble.lock.json').read_bytes(), original_lock)
        _, detailed_verdict = run('verdict', str(proj), '--boot', '200')
        self.assertEqual((proj / 'holdout-ledger.json').read_bytes(), original_ledger)
        self.assert_prefix_contract(detailed_blend, brief_blend)
        self.assert_prefix_contract(detailed_verdict, brief_verdict)
        record = (proj / 'RECORD.md').read_text()
        self.assertIn('```\n' + detailed_blend.rstrip() + '\n```', record)
        self.assertIn('```\n' + detailed_verdict.rstrip() + '\n```', record)
        # Same-recipe reuse must be visible, too, even without the legacy other-recipe warning.
        _, reused = run('verdict', str(proj), '--boot', '20')
        self.assertIn('already has 1 holdout run(s)', reused)

    def test_group_count_names_and_resampling_precedence(self):
        proj = Path(self.tmp.name)
        (proj / 'profile.json').write_text(json.dumps({'group': 'patient_id'}))
        d = SimpleNamespace(y=np.array([0., 1, 1, 1, 0]), group=np.array(['a', 'a', 'b', 'c', 'c']),
                            cfg={'task': 'binary', 'split': 'time'}, positive_label='ill', negative_label='well')
        self.assertEqual(ex.units(d, proj), (3, "groups identified by 'patient_id'"))
        self.assertIn('3 groups', ' '.join(ex.holdout_context(d, proj)))
        self.assertIn("Positive means 'ill': 3 of 5", ' '.join(ex.holdout_context(d, proj)))
        d.group = None
        self.assertEqual(ex.units(d, proj), (3, 'blocks of up to 2 consecutive rows in file order'))
        d.cfg['split'] = 'kfold'
        self.assertEqual(ex.units(d, proj), (5, 'rows'))

    def test_nonbinary_and_time_reports_do_not_use_binary_floors(self):
        proj = make(self.tmp.name, task='regression', split='time', n=120)
        # make() includes group IDs by default; remove them to exercise time blocks.
        truth = ens.read_csv(proj / 'holdout_truth.csv')
        write(proj / 'holdout_truth.csv', ['id', 'y'], [(r['id'], r['y']) for r in truth])
        run('blend', str(proj), '--method', 'mean')
        code, output = run('verdict', str(proj), '--boot', '20')
        self.assertEqual(code, 0)
        self.assertIn('11 blocks of up to 11', output)
        self.assertIn('RMSE', output)
        self.assertNotIn('AUC 0.5', output)
        self.assertNotIn('cutoff', output)

    def test_no_ensemble_and_accuracy_reports(self):
        proj = make(self.tmp.name, n=120)
        cfg = json.loads((proj / 'ensemble.json').read_text())
        cfg.update(metric='accuracy', positive='0')
        (proj / 'ensemble.json').write_text(json.dumps(cfg))
        run('blend', str(proj), '--method', 'single')
        _, output = run('verdict', str(proj), '--boot', '20')
        self.assertIn('VERDICT: NO ENSEMBLE.', output)
        self.assertIn("Positive means '0'", output)
        self.assertIn('no gain from combining', ' '.join(output.replace(ex.PREFIX, '').split()))
        run('blend', str(proj), '--method', 'mean')
        _, output = run('verdict', str(proj), '--boot', '20')
        self.assertIn('gain above is in accuracy', output)
        self.assertNotIn('Accuracy is reference only', output)

    def test_fixture_scores_and_decision_stay_unchanged(self):
        # Inject aggregate scores, not fictitious raw predictions for the real run.
        # The data here remains a separately generated synthetic project.
        proj = make(self.tmp.name, n=224)
        cfg = json.loads((proj / 'ensemble.json').read_text())
        cfg.update(metric='auc', min_gain=.01)
        (proj / 'ensemble.json').write_text(json.dumps(cfg))
        run('blend', str(proj), '--method', 'mean', '--brief')
        lock = json.loads((proj / 'ensemble.lock.json').read_text())
        lock['dev_gain'] = EXAMPLE['dev_gain']
        (proj / 'ensemble.lock.json').write_text(json.dumps(lock))
        values = list(EXAMPLE['scores'].values())
        answers = [values[0]['auc'], values[1]['auc']]
        answers += [v[m] for v in values for m in ('logloss', 'brier', 'accuracy')]
        with patch.object(ens, 'score', side_effect=answers), patch.object(
                ens, 'bootstrap_gain', return_value=(EXAMPLE['lo'], EXAMPLE['hi'], 'whole groups')):
            code, output = run('verdict', str(proj), '--brief')
        self.assertEqual(code, 0)
        entry = json.loads((proj / 'holdout-ledger.json').read_text())[-1]
        for key in ('gain', 'lo', 'hi'):
            self.assertAlmostEqual(entry[key], EXAMPLE[key])
        self.assertEqual(entry['verdict'], EXAMPLE['verdict'])
        self.assertIn('0.90694', output)
        self.assertIn('0.92023', output)
        self.assertIn('VERDICT: NOT SHOWN. The interval includes zero. Ship the single model.', output)


if __name__ == '__main__':
    unittest.main()
