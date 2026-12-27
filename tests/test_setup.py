from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_isolated_storage(tmp_path):
    initialize = runpy.run_path(str(REPO / "scripts" / "init_storage.py"))["initialize"]
    existing = tmp_path / "existing"
    existing.mkdir()
    original = existing / "user file"
    original.write_text("data")
    with pytest.raises(ValueError, match="no project marker"):
        initialize(existing)
    assert list(existing.iterdir()) == [original]
    root = tmp_path / "project — 存储"
    assert initialize(root) == initialize(root)
    assert (root / "cache" / "weights").is_dir()
    (root / "cache" / "weights").rmdir()
    (root / "cache" / "weights").symlink_to(existing, target_is_directory=True)
    with pytest.raises(ValueError, match="Invalid project directory"):
        initialize(root)


def test_scanner_rejects_public_repo_artifacts():
    scan = runpy.run_path(str(REPO / "scripts" / "check_staged.py"))["scan"]
    assert scan("project.py", b"print(1)") == []
    assert scan("weights.safetensors", b"small pointer")
    assert scan("project.py", b"t = '" + b"gh" + b"p_" + b"A" * 32 + b"'")
    assert scan("project.py", b"path = '" + b"/" + b"Users" + b"/example/repo'")
    assert scan("file.txt", b" " * (5 * 1024 * 1024 + 1))
    notebook = {
        "cells": [{"cell_type": "code", "outputs": [{"text": "sentinel"}], "execution_count": 1}]
    }
    assert scan("example.ipynb", json.dumps(notebook).encode())
    notebook_path = REPO / "notebooks" / "00_colab_setup.ipynb"
    assert scan(notebook_path.name, notebook_path.read_bytes()) == []
