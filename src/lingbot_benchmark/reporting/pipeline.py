from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ..eval.storage import atomic_write, digest
from ..protocol import require
from .data import Inputs, gather
from .figures import FIGURE_NAMES, TRAINING_FIGURE, write_figures
from .markdown import readme_results, with_generated_section
from .media import check_gif, export_gif, load_clips

ASSETS = Path("docs/assets")
SUMMARY = "phase5-metrics.json"


def _asset_digests(assets, figures, demos):
    paths = figures | {demo["gif"] for demo in demos}
    return {name: digest((assets / name).read_bytes()) for name in sorted(paths)}


def _verify_assets(assets, expected, demos):
    for filename in sorted(expected):
        path = assets / filename
        require(0 < path.stat().st_size < 5 * 1024**2, f"Invalid size for {filename}")
        if path.suffix == ".png":
            with Image.open(path) as image:
                require(image.format == "PNG", f"Invalid format for {filename}")
                image.verify()
        else:
            require(b"<svg " in path.read_bytes()[:512], f"Invalid format for {filename}")
    for demo in demos:
        check_gif(assets / demo["gif"])


def generate(drive_root, repo_root, *, ffmpeg="ffmpeg", check=False):
    inputs = Inputs(drive_root)
    metrics = gather(inputs)
    clips = load_clips(inputs)
    metrics["demos"] = [demo for demo, _ in clips]
    metrics["sources"] = inputs.sources
    assets = repo_root / ASSETS
    documents = {
        repo_root / "README.md": readme_results(metrics),
    }
    generated = {
        path: with_generated_section(path.read_text(encoding="utf-8"), content).encode("utf-8")
        for path, content in documents.items()
    }
    for path, content in generated.items():
        placeholder = re.search(rb"\bTBD\b|pending\s+A100", content, flags=re.IGNORECASE)
        require(placeholder is None, f"Unresolved report placeholder in {path.name}")
    expected = {
        f"{stem}.{extension}"
        for stem in (*FIGURE_NAMES, TRAINING_FIGURE)
        for extension in ("svg", "png")
    }
    stale = {f"{stem}.{ext}" for stem in ("phase3-loss", "phase3-id-ood") for ext in ("svg", "png")}
    if check:
        summary = (assets / SUMMARY).read_bytes()
        metrics["assets"] = _asset_digests(assets, expected, metrics["demos"])
        require(
            metrics["assets"] == json.loads(summary)["assets"], "Generated asset digest differs"
        )
        require(summary == _metrics_bytes(metrics), "Metrics JSON differs from Drive inputs")
        for path, data in generated.items():
            require(path.read_bytes() == data, f"{path.name} differs from Drive inputs")
        require(
            not any((assets / name).exists() for name in stale), "Outdated Phase 3 chart remains"
        )
        _verify_assets(assets, expected, metrics["demos"])
        return metrics
    with TemporaryDirectory(prefix="phase5-") as folder:
        work = Path(folder)
        write_figures(metrics, work)
        for demo, video in clips:
            mp4 = work / "source.mp4"
            mp4.write_bytes(video)
            export_gif(mp4, work / demo["gif"], ffmpeg)
            mp4.unlink()
        _verify_assets(work, expected, metrics["demos"])
        metrics["assets"] = _asset_digests(work, expected, metrics["demos"])
        for path in sorted(work.iterdir()):
            atomic_write(assets / path.name, path.read_bytes())
        atomic_write(assets / SUMMARY, _metrics_bytes(metrics))
        for name in stale:
            (assets / name).unlink(missing_ok=True)
        for path, data in generated.items():
            if path.read_bytes() != data:
                atomic_write(path, data)
    return metrics


def _metrics_bytes(metrics):
    return (
        json.dumps(metrics, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
