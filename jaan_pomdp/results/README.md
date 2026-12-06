# Final experiment outputs

`final/` contains one complete run of the code released in this folder.

| File | Contents |
| --- | --- |
| `protocol.json` | Configurations, seeds, fixed sample sizes, and code hashes |
| `selection.json` | Validation scores and selected depth and threshold |
| `validation.csv` | 4,608 validation policy-session evaluations |
| `primary.csv`, `primary.json` | 49,152 primary evaluations and paired estimates |
| `sweep.csv`, `sweep.json` | 36,864 evaluations across eight secondary conditions |
| `components.json` | Paired personalized-model and temporal-context ablations |
| `verification.json` | Numerical tests and agreement with the original experiment |
| `completion.json` | Completion status and execution time |

The primary comparison uses 8,192 independent chains with three sessions each.
The secondary sweep uses 256 chains per condition. Confidence intervals resample
whole chains 5,000 times. Secondary intervals are pointwise.

The secondary sweep includes its own eight-step default sample for comparisons
among all policies and the component ablations. The paper's primary eight-step
estimate comes from the separate, larger sample in `primary.json`.

Policy names in the output map to the paper as follows:

| Output name | Policy |
| --- | --- |
| `rollout_1` | Selective clarification with a remaining-session tail |
| `no_questions_full_session` | Exact action-only control |
| `planner` | Three-step search with zero terminal value |
| `context_aware_greedy` | Immediate expected-reward maximization |
| `confidence_threshold` | Validation-selected clarification threshold |
| `oracle` | Perfect-information reference |

Planning times describe local CPU action selection and include cache hits.
They are not hardware deployment benchmarks.

`language/` contains the separate OpenRouter experiment, including the cached
responses, language-driven episodes, and controlled interpretation-error sweep.
See [its result notes](language/README.md) for the protocol and final findings.
