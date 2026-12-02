"""prm.py — Probabilistic Roadmap (PRM): sampling, edge checking, connecting.

Lecture 5, slides 15-19: approximate C_free with a graph G = (V, E).
  V (vertices) = free configurations (x, y)
  E (edges)    = straight collision-free segments between nearby vertices

Part 1: sampling free configurations.
Pure numpy, no ROS.
"""
import numpy as np

from hw02_planner.cspace import is_free


def random_points_in_map(cspace, count, rng):
    """`count` uniformly random (x, y) points inside the map bounds, in metres."""
    # Bounds come from the map's own metadata (never a hardcoded 8 x 6)
    x_min, y_min = cspace.origin_x, cspace.origin_y
    x_max = x_min + cspace.width * cspace.resolution
    y_max = y_min + cspace.height * cspace.resolution
    # Uniform: every place in the room has the same chance
    xs = rng.uniform(x_min, x_max, count)
    ys = rng.uniform(y_min, y_max, count)
    # Shape (count, 2): one row per point, columns are x and y
    return np.column_stack([xs, ys])


def sample_free_configurations(cspace, n_samples, rng, max_attempts=None, batch_size=500):
    """Rejection sampling (lecture 5, slide 22): keep only points in C_free.

    Stops when n_samples free points were found OR the attempt budget is used up.
    Returns (samples, attempts): samples is an array (k, 2) with k <= n_samples.
    """
    if max_attempts is None:
        # Finite budget: the loop can never run forever, even on a fully blocked map
        max_attempts = 20 * n_samples

    kept = []          # list of arrays of free points
    n_kept = 0
    attempts = 0

    while n_kept < n_samples and attempts < max_attempts:
        # Draw a batch at once (much faster than one point at a time),
        # but never more than what is left of the budget
        count = min(batch_size, max_attempts - attempts)
        points = random_points_in_map(cspace, count, rng)
        attempts += count

        # The rejection step: one cell lookup per point, thanks to C-space
        free = is_free(cspace, points[:, 0], points[:, 1])
        kept.append(points[free])
        n_kept += int(free.sum())

    samples = np.vstack(kept) if kept else np.empty((0, 2))
    # We may have found a few extra in the last batch: keep exactly n_samples
    return samples[:n_samples], attempts