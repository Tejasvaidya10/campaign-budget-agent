# Campaign decision agent

This agent chooses qualified marketing bookings from read-only as-of evidence. The scored file contains 500 requests. Its SHA-256 is `63ce2e6af27b57ec2061e1b8e75b101308cac0eb9300e64c0d588aa6b31df3d8`.

## Commands

The supported runtime is **Python 3.11 or newer**. Run the syntax gate with:

```sh
python3.11 -m compileall -q code
```

The scored run used these commands from the checkout root to generate the CSV and copy it unchanged to the submission path.

```sh
CONTEST_LOOP_TIER=sonnet CONTEST_STEP_CEILING_MICROUSD=76000000 python3 -u code/main.py --provider claude --workers 6 --output work/round2/final/output.csv --run-dir work/round2/final/traces
cp work/round2/final/output.csv output.csv
```

`CONTEST_LOOP_TIER=sonnet` selects Sonnet 4.6 for the decision loop. `CONTEST_STEP_CEILING_MICROUSD=76000000` caps cumulative generation reservations and measured usage at $76, leaving $9 of the $85 ledger for the final semantic audit. Reservations survive interruptions. The owner-only credentials file is `work/.env`.

Place the supplied dataset next to the extracted `code/` directory. From that parent directory, install `code/requirements.txt` and run the offline reproduction.

```sh
python3 code/replay.py --dataset dataset --traces code/traces/scored --output reproduced.csv
```

Replay binds the records to the request order, dataset fingerprints, tool arguments, media hashes and captured model messages. It reruns the decision rules and validates the CSV hash. Recorded OCR observations are reused only when the rendered pixels and remaining inputs match. The live command may yield different wording or tool choices.

## Booking and evaluation

Claude chooses tools for briefs, cutoff-filtered evidence, creative inspection, assignment quality, approvals, metrics, allocation and signed tests. Python enforces scope eligibility, caps, budget, overlap, projected booking metrics and secondary limits. Creative checks distinguish the catalog from the served image or played window. A focused review investigates unresolved cues. Confirmed violations block funding. Remaining uncertainty is disclosed in the rationale. The finalizer accepts the verified amounts and can use the verified fallback.

Every row is checked against original sources. The semantic audit looks up exact prior CSV row bytes on the same dataset, sends changed records to Haiku 4.5 and uses Sonnet 4.6 to confirm remaining FAILs. The audit sees the request, verified metrics, final row and cited evidence. Local verdicts differ from the hidden contest score.

`python3 -m unittest discover -s code/tests -q` runs the unit suite. The worked-sample harness matched 37/37 cases and 222/222 signals after the approval revision. The sample answers are used by the regression harness. Media analysis samples frames and cannot establish facts outside the sampled evidence. Live model results and OCR can vary.

## Observed routing

500 cases averaged 3.70 model turns. 2 used the verified fallback (0.4%).

| Tool | Calls |
|---|---:|
| finalize_plan | 528 |
| allocate_rollout | 498 |
| query_case_evidence | 494 |
| compute_metrics | 367 |
| inspect_creatives | 319 |
| audit_assignments | 318 |
| review_approval_block | 142 |
| price_test | 109 |
| get_campaign_brief | 60 |
| extract_booking_options | 27 |
| choose_booking_options | 15 |
| recheck_frame | 8 |

