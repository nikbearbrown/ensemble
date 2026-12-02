# Report fixtures

`legacy-blend.txt` and `legacy-verdict.txt` were captured from the unmodified
`scripts/ens.py` before this change. Input is `test_ens.make(n=120, seed=42)`;
commands are `blend --method mean` then `verdict --boot 200`. They freeze the
original byte-level output independently of the new explanation formatter.

`worked-example.json` preserves the user's aggregate 224-row example.
`worked-example-explanations.txt` freezes the text derivable from those aggregates.
It deliberately omits a group count, individual false-alarm/miss breakdown and
actual score range: those were not supplied. Raw-row reporting is tested separately
with synthetic predictions, including equality at the 0.5 cutoff, group/row/block
sampling, real label names, calibration endpoints and ledger reuse.

All tests use temporary synthetic projects; they never rescore a real holdout.
