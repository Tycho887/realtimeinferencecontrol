"""Locate cached model snapshots without requiring a network lookup."""
from __future__ import annotations

import os
from pathlib import Path


def cached_snapshot(model_id: str) -> Path | None:
    local = Path(model_id).expanduser()
    if local.is_dir():
        return local.resolve()
    hub = Path(os.environ.get("HF_HUB_CACHE", os.environ.get(
        "HUGGINGFACE_HUB_CACHE", str(Path(os.environ.get(
            "HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"))))
    model = hub / ("models--" + model_id.replace("/", "--"))
    reference = model / "refs/main"
    if reference.is_file():
        snapshot = model / "snapshots" / reference.read_text().strip()
        if snapshot.is_dir():
            return snapshot
    snapshots = sorted((model / "snapshots").glob("*"))
    return snapshots[-1] if snapshots else None
