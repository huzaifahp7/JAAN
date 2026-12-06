# JAAN: Belief-Aware Action Selection

A self-contained AA228/CS238 project on deciding when a shared household assistant
should change a device setting or ask a question.

**[Read the paper](paper/JAAN_Final_Report.pdf)** · **[Model and planner](src)** · **[Results](results/final)**

The controller maintains a Bayesian belief over the active user and context. It
combines a short POMDP search with an exact value estimate for device actions over
the remaining session. Questions cost time and utility, so the controller asks
only when the expected benefit warrants the interruption.

## Main result

The primary experiment compares selective clarification with a planner that
optimizes the same device actions over the full session without asking questions.
Both use the same 24,576 simulated eight-decision sessions, grouped into 8,192
independent three-session chains.

| Metric | No questions | Selective clarification |
| --- | ---: | ---: |
| Discounted reward per session | -4.0855 | -3.8376 |
| Device mismatch | 12.85% | 10.84% |
| Questions per session | 0 | 0.1305 |

The paired reward improvement is **0.2478**, with a **95% confidence interval of
[0.2119, 0.2856]**. Reward includes mismatch, interruption, and switching costs.
The experiment uses three recorded preference profiles and simulated observations.

![Device mismatch across session lengths](paper/figures/session_length.png)

## OpenRouter language experiment

Gemini 2.5 Flash Lite interprets a fixed benchmark of household requests. We hold
out 144 requests across 48 activity families and feed its context probabilities
into the planner. With eight decisions, clarification reduces device mismatch
from **16.75% to 12.81%** and improves reward by **0.330 [0.239, 0.414]**.

The model classifies all informative test requests correctly and preserves
uncertainty on underspecified requests. Forcing those ambiguous outputs into a
98%-confidence label increases mismatch from 18.43% to 30.02%. A separate injected
error sweep shows that confident wrong-context inputs still damage planning.
See [the benchmark](data/LANGUAGE.md) and [saved results](results/language/README.md).

![Language inputs and interpretation errors](paper/figures/language_experiment.png)

## Run

Use Python 3.11 or newer from this folder. The core simulation and replay of cached
language interpretations run locally on a CPU without API keys or other JAAN modules.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Inspect a reproducible decision trace:

```bash
python scripts/demo.py
```

A small execution check:

```bash
python scripts/run_experiments.py --output results/local_quick
```

Reproduce the paper's complete validation and test runs:

```bash
python scripts/run_experiments.py --full --output results/local_full
python scripts/make_figures.py --results results/local_full
```

The full run takes a few minutes on a laptop. Each output folder contains the
protocol, validation scores, session outcomes, and paired confidence intervals.
The runner refuses to overwrite an existing run. The quick mode checks execution
with smaller samples and does not reproduce the paper's estimates.

Replay the language experiment using the included OpenRouter responses:

```bash
python scripts/run_language_experiment.py --output results/language_replay/evaluation
python scripts/run_interpretation_errors.py --output results/language_replay/errors
```

The error runner defaults to the original cached evaluation. To replay the complete
pipeline from a new API run, keep its responses and evaluation in the same folder:

```bash
python scripts/query_language_model.py --env ../.env --output results/language_new
python scripts/run_language_experiment.py --responses results/language_new --output results/language_new/evaluation
python scripts/run_interpretation_errors.py --results results/language_new --output results/language_new/errors
python scripts/make_language_figures.py --results results/language_new
```

Only the first command makes paid API calls. It reads `OPENROUTER_API_KEY` from the
environment or the supplied env file. It caches each response and never saves the
key. The reported run used 180 calls and cost $0.0088181. New calls can yield
different responses, so the included cache is the reproducible paper input.

## Code guide

| File | Purpose |
| --- | --- |
| `src/data.py` | Load and validate the recorded preferences |
| `src/model.py` | State model, observation likelihoods, Bayesian updates, and reward |
| `src/planning.py` | Remaining-session rollout and exact action-only tail |
| `src/simulation.py` | Generate sessions and evaluate paired policies |
| `src/experiments.py` | Validation selection, condition sweep, and primary comparison |
| `src/statistics.py` | Paired bootstrap over independent chains |
| `src/language.py` | Language beliefs, validation calibration, and matched sessions |
| `tests/` | Numerical checks against independent dynamic programs and exhaustive search |

The dataset contains 36 binary device preferences and nine context-specific asking
costs. Each session uses four devices and one of three contexts. The condition
sweep varies observation noise and session length and removes personalized
profiles or between-session context persistence. See [the data notes](data/README.md)
and [result files](results/README.md).

## Build the paper

With a TeX installation that provides `latexmk`:

```bash
bash scripts/build_paper.sh
```

The paper uses the official NeurIPS preprint style with a course-project footer.
Edit `paper/contributions.tex` to add the team's individual roles before submission.
The project uses the parent JAAN repository's AGPL-3.0 license.
