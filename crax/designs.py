"""Design files.

A design is a folder (``designs/<key>/`` in the repository) with

* ``design.npy`` -- the design variables ``x`` on the native element grid, shape ``(nely, nelx)`` (row = y), values
  in ``[0, 1]`` (binarized paper designs are 0/1), and
* ``metadata.json`` -- at least the projection sharpness at which ``x`` is evaluated (``evaluation.projection_beta``,
  1024 for the paper designs) and, for paper designs, ``key``, ``paper_name``, solid fractions,
  ``specific_value_divisor``, binarization rule and provenance (see ``designs/README.md``).

:func:`save_design` writes the same layout (with a minimal ``metadata.json``). :func:`load_design` also accepts a
design key (looked up in ``./designs`` and in the repository's ``designs/``), a bare ``.npy`` file, and a folder in
the layout of the original optimization runs (``final_design.npy`` with ``summary.json``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np


@dataclass
class Design:
    """Design variables ``x`` ``(nely, nelx)`` and the projection sharpness ``beta`` they are evaluated at."""

    x: np.ndarray
    beta: float = 1024.0
    name: str = "design"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=np.float64)
        if self.x.ndim != 2:
            raise ValueError(f"design variables must be a 2D (nely, nelx) array, got shape {self.x.shape}")
        self.beta = float(self.beta)

    @property
    def shape(self):
        """Native element grid ``(nely, nelx)``."""
        return self.x.shape

    @property
    def solid_fraction(self) -> float:
        """Mean of the design variables (the binary volume fraction of a binarized design)."""
        return float(np.mean(self.x))

    @property
    def specific_divisor(self) -> float:
        """Divisor of specific values: ``metadata["specific_value_divisor"]`` (the paper's SI Table S3 values) or the
        solid fraction."""
        return float(self.metadata.get("specific_value_divisor", self.solid_fraction))


DesignLike = Union[Design, np.ndarray, str, Path]


def _metadata_beta(meta: dict):
    evaluation = meta.get("evaluation") or {}
    for value in (evaluation.get("projection_beta"), meta.get("physical_density_beta"), meta.get("beta")):
        if value is not None:
            return float(value)
    return None


def find_design(name: Union[str, Path]) -> Path:
    """Path of a design given as a path or as a key of the repository's ``designs/`` folder."""
    path = Path(name)
    if path.exists():
        return path
    for root in (Path.cwd() / "designs", Path(__file__).resolve().parents[1] / "designs"):
        if (root / str(name)).exists():
            return root / str(name)
    raise FileNotFoundError(f"design {name!r} not found (a path, or a key of designs/)")


def load_design(path: Union[str, Path], beta: Optional[float] = None) -> Design:
    """Read a design folder (``design.npy`` + ``metadata.json``), a design key or a ``.npy`` file; ``beta`` overrides
    the stored projection sharpness."""
    path = find_design(path)
    meta: dict[str, Any] = {}
    if path.is_dir():
        if (path / "design.npy").exists():
            x = np.load(path / "design.npy")
        elif (path / "final_design.npy").exists():
            x = np.load(path / "final_design.npy")
        else:
            raise FileNotFoundError(f"no design.npy in {path}")
        if (path / "metadata.json").exists():
            meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        elif (path / "summary.json").exists():
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            final_beta = (summary.get("final") or {}).get("beta", summary.get("final_beta"))
            if final_beta is not None:
                meta["beta"] = float(final_beta)
        name = meta.get("key", meta.get("name", path.name))
    else:
        x = np.load(path)
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        name = meta.get("name", path.stem)
    if beta is None:
        beta = _metadata_beta(meta)
    return Design(x=x, beta=1024.0 if beta is None else float(beta), name=str(name), metadata=meta)


def save_design(design: Design, folder: Union[str, Path], **metadata) -> Path:
    """Write ``design.npy`` and ``metadata.json`` to ``folder`` (created) and return the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "design.npy", np.asarray(design.x, dtype=np.float64))
    meta = dict(design.metadata)
    meta.update(metadata)
    evaluation = dict(meta.get("evaluation") or {})
    evaluation["projection_beta"] = float(design.beta)
    meta.update({"key": design.name, "evaluation": evaluation,
                 "cell": {"nelx": int(design.x.shape[1]), "nely": int(design.x.shape[0])}})
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return folder


def as_design(design: DesignLike, beta: Optional[float] = None) -> Design:
    """Coerce an array, path or :class:`Design` to a :class:`Design` (``beta`` overrides)."""
    if isinstance(design, Design):
        return design if beta is None else Design(design.x, float(beta), design.name, dict(design.metadata))
    if isinstance(design, (str, Path)):
        return load_design(design, beta=beta)
    return Design(x=np.asarray(design), beta=1024.0 if beta is None else float(beta))
