# OpenRouter interpretation and planner results

We evaluate Gemini 2.5 Flash Lite on 180 fixed synthetic requests, with 36 used
for validation and 144 held out for testing. The API receives request text and
context definitions only. The benchmark uses the original three recorded
preference profiles for simulation.

## Final results

Eight-decision results average 6,912 paired sessions per condition. All controllers
can ask questions except the final row. Gold context leaves identity uncertain.

| Input | Reward | Device mismatch | Questions |
| --- | ---: | ---: | ---: |
| Gold context | -3.767 | 9.83% | 0.253 |
| No text | -6.826 | 18.43% | 0.604 |
| Forced label, 98% confidence | -5.590 | 16.56% | 0.262 |
| LLM probabilities | -4.779 | 12.81% | 0.355 |
| LLM probabilities, no questions | -5.109 | 16.75% | 0 |

With the same probability input, clarification improves reward by 0.330, with a
95% family-bootstrap interval of [0.239, 0.414]. At sixteen decisions, the gain is
1.426 [1.230, 1.611], and mismatch falls from 15.39% to 8.34%.

The model correctly classifies all 96 informative test requests. It returns
uniform probabilities on all 48 underspecified requests. Deterministic argmax
selects ordinary work in those ties, producing 33.3% latent-label accuracy on
that balanced subset. This measures missing information, not semantic mistakes.
The forced-label control assigns its own 98% confidence. On underspecified
requests, it has 30.02% mismatch versus 18.43% when the planner keeps probabilities.

The controlled error sweep permutes the probabilities of informative requests.
At a nominal 25% error rate, eight-decision mismatch with clarification rises
from 10.00% to 16.30%. Clarification still gains 0.192 [0.084, 0.299] reward over
no questions. These deliberately injected errors do not estimate the API's
natural error rate. The benchmark does not establish performance on real speech.

## Files

| File | Contents |
| --- | --- |
| `protocol.json` | Frozen language protocol and input hashes |
| `model_metadata.json` | OpenRouter model catalog entry at execution |
| `responses/` | 180 raw responses, request hashes, timing, and usage |
| `api_usage.json` | Tokens, provider, API cost, and inference duration |
| `hardware.json` | Local CPU, memory, software, and execution details |
| `evaluation/calibration.json` | Validation log loss and selected uniform mixing weight of zero |
| `evaluation/interpretation.json` | Accuracy, confusion matrices, log loss, and Brier scores |
| `evaluation/episodes.csv.gz` | 82,944 controller-session outcomes |
| `evaluation/request_metrics.csv` | Outcomes averaged over simulation replicates |
| `evaluation/summary.json` | Paired family-bootstrap estimates by wording and duration |
| `evaluation/completion.json` | Execution time and source/response hashes |
| `errors/` | Injected-error protocol, outcomes, summaries, and execution record |
| `verification.json` | Test and independent result-consistency checks |

The error output contains 110,592 matched records across four nominal rates.
Only 13,632 require new simulation because identical baseline and corrupted
inputs reuse their exact outcomes. Across the two stages, we compute 96,576
controller-session outcomes. Simulation repetitions do not add independent
language examples. Intervals resample the 48 test families within context strata,
keeping all wording variants, users, and replicates together.

The original rollout depth stays at one. The validation-only calibration selects
zero uniform mixing, so `raw_probabilities` and `calibrated_probabilities` coincide.
The API calls cost $0.0088181 and use Google AI Studio through OpenRouter.
Planner simulation runs on a local Apple M2 Pro CPU. No Modal job runs.
