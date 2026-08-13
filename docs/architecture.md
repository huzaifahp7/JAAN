<!-- How JAAN is put together: subsystems, data flow, and the reasoning behind them. -->

# Architecture (v0.1)

## Flow

```text
text ─► route_command ─► RouteResult ─► JaanRuntime._act ─► response
         (brain/router)                  │                    │
                                         ├─ MemoryStore       │
                                         └─ StateStore        │
                                                              ▼
                                                          EventLog
```

One turn in, one turn out, one JSON line appended. No hidden state between turns.

## Modules

| Module | Holds |
|---|---|
| `jaan/brain/schemas.py` | All shared pydantic models. Everything else imports from here. |
| `jaan/brain/router.py` | Text → `RouteResult`. Pure function, no I/O. |
| `jaan/brain/responder.py` | `JaanRuntime`: route → act → respond → log. |
| `jaan/memory/store.py` | Notes. Append-only JSONL, keyword search. |
| `jaan/memory/events.py` | Trajectory log. Append-only, never mutated. |
| `jaan/state/store.py` | Current mode/project/scratchpad. One JSON file, rewritten whole. |
| `app/config.py` | Path resolution. |
| `app/main.py` | REPL. |

`jaan/` is the library and never imports `app/`. Paths flow in from the app layer.

## Memory vs state

Memory is what JAAN knows: many notes, appended, searched. State is what is true
right now: a few fields, overwritten, always fully loaded. Different lifecycles,
so different stores.

## Data files

| File | Format |
|---|---|
| `data/memory/memories.jsonl` | one `MemoryNote` per line |
| `data/state.json` | one `JaanState` object |
| `data/logs/interactions.jsonl` | one `InteractionLog` per line |

JSONL because appends need no rewrite and a corrupt line costs one record.
Location is resolved by `app/config.py`, not hardcoded.

## Target hardware

**Raspberry Pi is the first real device.** It runs full CPython, so JAAN core
deploys there unchanged — same repo, same code, no port. What has to stay true
for that to keep working:

- No hardcoded machine paths. `app/config.py` resolves the data directory from
  `$JAAN_DATA_DIR`, then the repo, then the platform user-data dir.
- No macOS-only assumptions. `pathlib` everywhere, no shell-outs.
- Dependencies stay light enough to install on ARM.
- Anything touching hardware (`components/`, `vision/`, `audio/`) goes behind an
  interface with a simulated implementation, so the laptop can still run
  everything.

Board choice, wiring, and peripherals live in [hardware_design.md](hardware_design.md).

## Why the router is rules, for now

`route_command` is a pure function with no I/O and no model call. Same input,
same route, every time — so a wrong answer is one greppable branch, not an
inference to reproduce. `RouteResult` already carries `confidence` and
`reasoning`, which is the seam a model plugs into later without the deterministic
path changing.

## Deliberate omissions

- **No tool registry.** Four tools dispatch by `if` in `_act`. A registry would
  add indirection between a failure and its cause.
- **No embeddings.** Keyword overlap until it demonstrably fails.
- **No dedup.** Saying the same thing twice stores two notes.
