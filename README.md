# JAAN

A second brain.

**v0.1 — rule-based brainstem.** No STT, no LLM, no hardware yet:

```text
text input → route intent → read/write memory/state → return response → save trajectory
```

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pydantic

python scripts/run_cli.py
```

## Try

```text
You:  remember that I prefer quiet focus mode at night
JAAN: Got it. I'll remember: I prefer quiet focus mode at night

You:  what do you remember about focus mode?
JAAN: Here is what I remember:
      - I prefer quiet focus mode at night

You:  set mode to focus
JAAN: Done. I set current_mode to focus.

You:  what mode are you in?
JAAN: current_mode is currently: focus
```

Wipe everything back to a clean slate with `python scripts/reset_state.py`.

## Where things go

`data/memory/memories.jsonl` — notes · `data/state.json` — current state ·
`data/logs/interactions.jsonl` — every turn, for later feedback and RL.

Set `JAAN_DATA_DIR` to relocate all three. See [.env.example](.env.example).

## Docs

[architecture.md](docs/architecture.md) · [roadmap.md](docs/roadmap.md) ·
[project_log.md](docs/project_log.md)
