# JAAN: Belief-Aware Action Selection

A self-contained AA228/CS238 project on deciding when a shared household assistant
should change a device setting or ask a question.

**[Read the paper](paper/JAAN_Final_Report.pdf)** · **[Overleaf source](paper/overleaf.zip)** · **[Model and planner](jaan_pomdp)** · **[Results](results/final)**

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

## Run

Use Python 3.11 or newer from this folder. The experiment runs locally on a CPU
and requires no API keys, language model, hardware, or other JAAN modules.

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

## Code guide

| File | Purpose |
| --- | --- |
| `jaan_pomdp/data.py` | Load and validate the recorded preferences |
| `jaan_pomdp/model.py` | State model, observation likelihoods, Bayesian updates, and reward |
| `jaan_pomdp/planning.py` | Remaining-session rollout and exact action-only tail |
| `jaan_pomdp/simulation.py` | Generate sessions and evaluate paired policies |
| `jaan_pomdp/experiments.py` | Validation selection, condition sweep, and primary comparison |
| `jaan_pomdp/statistics.py` | Paired bootstrap over independent chains |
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
