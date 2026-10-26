"""Helpers of the command-line tests: tiny protocols and an in-process runner of ``crax``."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from crax import cli

#: phase-field length for 12-element cells (3 elements per l)
ELL = 0.25
TINY_PROTOCOL = {"name": "custom", "refinement": 1, "beta": 1024, "max_strain": 0.02, "load_steps": 3,
                 "staggered_sweeps": 1}


def grid_design(nely=12, nelx=12, walls=(3, 9)):
    x = np.zeros((nely, nelx))
    for w in walls:
        x[:, min(w, nelx - 1)] = 1.0
        x[min(w, nely - 1), :] = 1.0
    return x


def run_cli(args, tmp_path=None, data=None):
    """Run ``crax <args>`` in process; ``data`` is written to an input file first. Returns (exit code, output)."""
    if data is not None:
        path = Path(tmp_path) / f"input_{abs(hash(json.dumps(data, sort_keys=True)))}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        args = list(args) + [str(path)]
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli.main(list(args))
    return code, json.loads(buf.getvalue())


def validate_output(command, out):
    import jsonschema
    from referencing import Registry, Resource
    store = cli.load_schema_store()
    schema = next(s for s in store.values() if s["$id"].endswith(f"/{command}.output.schema.json"))
    registry = Registry().with_resources([(sid, Resource.from_contents(s)) for sid, s in store.items()])
    jsonschema.Draft202012Validator(schema, registry=registry).validate(out)
