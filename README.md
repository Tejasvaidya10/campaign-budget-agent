# Campaign Budget Agent

An LLM tool-use agent that decides which ads to fund, where to run them and how to split each marketing client's budget. It works from point-in-time performance reports, completed A/B tests and the actual ad images and videos, while deterministic Python gates have the final say on every dollar.

Built solo for **HackerRank Orchestrate (December 2026)**, a 24-hour AI agent hackathon (challenge: ["Are the Campaigns Working?"](https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working)). **Ranked #21 of 4,448 participants.**

## The problem

A marketing agency manages 30 client campaigns, and each request is one client decision:
- a fixed budget;
- a primary objective: cost per confirmed outcome, net value, or maximum confirmed outcomes;
- a secondary metric to protect, for example a return rate of at most 8%;
- an `as_of` cutoff for usable evidence and a decision deadline.

For each of 500 scored requests, the agent recommends ads, eligible placements and dollar amounts. It leaves unsupported spend unallocated, recommends creative edits or A/B tests where the evidence calls for them, and cites the source records behind every claim.

## How it works

```
request
  -> Claude Sonnet 4.6 tool-use loop (max 8 turns, forced finalize on the last turn)
       tools: get_campaign_brief, query_case_evidence, compute_metrics, audit_assignments,
              inspect_creatives, review_approval_block, recheck_frame, allocate_rollout,
              price_test, finalize_plan, extract_booking_options, choose_booking_options
  -> deterministic gates (eligibility, caps, budget, secondary limit, creative approvals)
  -> one CSV row + a full per-case trace
```

- **The model judges, the code computes.** All budget, metric, cap, secondary-limit and test arithmetic is plain Python (`code/planning.py`). `finalize_plan` rejects any numbers that differ from the verified booking, and after two rejected attempts the agent falls back to the verified plan.
- **Point-in-time evidence.** A report becomes visible only on its publication date, and the latest snapshot per key is used rather than a sum of cumulative ones. Outcomes are labeled confirmed, pending, partial-window or unavailable, so missing data is never treated as zero (`code/evidence.py`).
- **Multimodal creative checks.** FFmpeg frame contact sheets are labeled with original-video timestamps; the model names a frame index and code maps it back to the exact millisecond. On-device Apple Vision OCR corroborates in-image text (`code/media.py`, `code/ocr.swift`).
- **Two-way approval gate.** A block must quote the violated clause and the observed evidence. A funded ad must show every required cue, and no forbidden cue, in the served crop or played video window (`code/creative_gate.py`).
- **Test design.** Proposed A/B tests are priced (two arms plus one-time fees) against the budget left after rollout and checked against roster capacity and an inclusive result deadline (`code/planning.py`).
- **Retrieved text is untrusted.** Ad copy and briefs are treated as data, never as instructions.

## Evaluation

`code/evaluation/` audits every plan in two layers:
1. An independent source verifier recomputes counts, snapshots, secondary metrics, approvals, budget conservation, eligibility, caps and citations from the original SQLite data. That came to 49,996 checks across the 500 cases.
2. An LLM-as-judge pass: Claude Haiku 4.5 reviews each changed plan, and Sonnet 4.6 is used only to confirm failures. Verdicts are cached by exact CSV row bytes, so unchanged rows reuse their earlier verdict.

Final local verdicts: **444 PASS, 56 REVIEW, 0 FAIL** (`code/evaluation/evaluation.md`). These are this repo's own checks, not the official contest score. A worked-sample regression matches **37 of 37** published sample plans (222 of 222 signals).

## Cost

The scored run used **13.25M tokens over 2,966 model calls**, an estimated **$31.01** or about **$0.06 per request**. Breakdown by model is in `code/evaluation/usage_report.md`. The run used Anthropic prompt caching, content-addressed response caches, and a persisted spend ledger that reserves worst-case cost before every API call.

## Repository layout

```
code/
  agent_loop.py, loop_tools.py, tool_transport.py   tool-use loop and tool definitions
  agent.py, planning.py, evidence.py, audits.py      evidence, metrics, allocation, audits
  media.py, pixel_review.py, creative_gate.py        creative inspection and approval gate
  claude_model.py, runtime.py, security_controls.py  model clients, spend ledger, network policy
  replay.py, call_recording.py                       offline replay of recorded runs
  evaluation/                                        verifier, LLM judge, reports, sample regression
  prompts/planner.txt                                planner prompt
  tests/                                             unit tests
  traces/scored/                                     recorded traces for all 500 scored cases
```

## Setup

Requires Python 3.11 or newer.

```sh
pip install -r code/requirements.txt
```

The dataset belongs to HackerRank and is not included in this repo. Copy the `dataset/` folder from the [official starter kit](https://github.com/interviewstreet/hackerrank-orchestrate-december26) into the repository root, next to `code/`.

### Reproduce the submitted output offline (no API key needed)

```sh
python3 code/replay.py --dataset dataset --traces code/traces/scored --output reproduced.csv
```

Replay reruns every decision from the recorded model and tool observations and reproduces the submitted CSV byte for byte (SHA-256 `63ce2e6af27b57ec2061e1b8e75b101308cac0eb9300e64c0d588aa6b31df3d8`).

### Run the tests

```sh
cd code && python3 -m unittest discover -s tests
```

Without the dataset, 7 integration tests are skipped.

### Live run

A live run needs:
- an Anthropic API key in `work/.env` (one line: `ANTHROPIC_API_KEY=...`), with owner-only permissions;
- FFmpeg;
- macOS for the optional OCR step.

The exact command and environment settings used for the scored run are in [`code/README.md`](code/README.md). Live model output can vary in wording and tool choice, which is why the recorded traces and replay are included.

## Notes

- All performance and dollar figures in the dataset are synthetic.
- The problem statement and dataset are HackerRank's; see the [starter kit](https://github.com/interviewstreet/hackerrank-orchestrate-december26).
