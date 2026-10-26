# agents/

This folder is the interface between CRAX and AI agents (and anyone who prefers JSON over Python). It holds no code;
the command line itself is `crax/cli.py`, installed as the `crax` command.

| Path | Contents |
|---|---|
| [AGENTS.md](AGENTS.md) | what CRAX does and does not do, the four commands, interface conventions, guardrails, what results mean, compute budget |
| [recipes/](recipes/) | step-by-step task recipes: evaluate a design along a direction, compute a rose and $D$, optimize a cell, certify against the canonical cells |
| [schemas/](schemas/) | JSON Schemas (2020-12) of the input and output of `crax simulate`, `evaluate`, `optimize` and `certify`, with shared definitions in `common.schema.json` |
| [examples/](examples/) | example inputs, one per typical task; `*_smoke.json` are quick install checks |

The commands take a JSON input and print a JSON result:

```bash
crax simulate agents/examples/simulate.json --output result.json
```

Every output repeats its units, the fully resolved input and the phase-field length used, so a result can be checked and
reproduced from the output alone. The schemas and examples are tested in `tests/cli/`.

Field names inside `model`, `model.material` and `disorder` are those of the Python configuration classes
(`crax.Problem`, `crax.Material`, `crax.Disorder`; see `docs/api.md`), so a JSON input translates directly into Python.
