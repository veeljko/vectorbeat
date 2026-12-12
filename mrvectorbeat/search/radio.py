"""Prepare audio vectors and compare the two Radio searches."""

from importlib import import_module
from statistics import fmean
from time import perf_counter_ns

import numpy as np

from mrvectorbeat.normalization.normalization import z_score


AUDIO_FEATURES = (
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
)
SONG_COLUMNS = ("track_id", "track_name", "track_artist")
BENCHMARK_K = (5, 10, 20, 30)
RADIO_ARTIFACT_VERSION = 2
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
