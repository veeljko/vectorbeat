"""Prepare audio vectors and compare the two Radio searches."""

from importlib import import_module
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

import numpy as np

from mrvectorbeat.normalization.normalization import z_score


_config = {}
with Path(__file__).with_name("radio.evn").open(encoding="utf-8") as _config_file:
    for _line in _config_file:
        _line = _line.strip()
        if _line and not _line.startswith("#"):
            _key, _value = _line.split("=", 1)
            _config[_key.strip()] = _value.strip()

AUDIO_FEATURES = tuple(name.strip() for name in _config["AUDIO_FEATURES"].split(","))
SONG_COLUMNS = tuple(name.strip() for name in _config["SONG_COLUMNS"].split(","))
BENCHMARK_K = tuple(int(k) for k in _config["BENCHMARK_K"].split(","))
RADIO_ARTIFACT_VERSION = int(_config["RADIO_ARTIFACT_VERSION"])
KDTree = import_module(".kd-tree.kd-tree", __package__).KDTree


def build_radio(catalog):
    """Normalize the audio features once and prepare the search artifact."""
    points = catalog[list(AUDIO_FEATURES)].to_numpy(dtype=float)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Radio zahteva katalog sa potpunim numeričkim audio-osobinama.")

    normalized, mean, std_dev = z_score(points)
    artifact = {
        "version": RADIO_ARTIFACT_VERSION,
        "songs": catalog[list(SONG_COLUMNS)].reset_index(drop=True),
        "families": tuple(catalog["porodica"]),
        "features": AUDIO_FEATURES,
        "mean": mean,
        "std_dev": std_dev,
        "tree": KDTree(normalized),
    }
    artifact["benchmark"] = _benchmark(artifact)
    return artifact


def compare_song_searches(artifact, query_index, k):
    """Run both searches for the same song and report results, times and work."""
    tree, families = artifact["tree"], artifact["families"]

    start = perf_counter_ns()
    neighbors, visited = tree.nearest_song_families(query_index, k, families)
    tree_ms = (perf_counter_ns() - start) / 1_000_000

    start = perf_counter_ns()
    linear_neighbors, compared = tree.linear_song_neighbors(query_index, k, families)
    linear_ms = (perf_counter_ns() - start) / 1_000_000

    return {
        "neighbors": neighbors,
        "same": neighbors == linear_neighbors,
        "tree_ms": tree_ms,
        "linear_ms": linear_ms,
        "visited": visited,
        "compared": compared,
    }


def _benchmark(artifact):
    song_count = len(artifact["songs"])
    sample = np.linspace(0, song_count - 1, num=min(12, song_count), dtype=int)
    rows = []
    for k in BENCHMARK_K:
        runs = [compare_song_searches(artifact, int(index), k) for index in sample]
        if any(not run["same"] for run in runs):
            raise RuntimeError(f"Radio pretrage se ne slažu za k={k}.")
        tree_ms = fmean(run["tree_ms"] for run in runs)
        linear_ms = fmean(run["linear_ms"] for run in runs)
        rows.append({
            "k": k,
            "queries": len(runs),
            "tree_ms": tree_ms,
            "linear_ms": linear_ms,
            "visited": fmean(run["visited"] for run in runs),
            "compared": fmean(run["compared"] for run in runs),
            "speedup": linear_ms / tree_ms,
        })
    return rows
