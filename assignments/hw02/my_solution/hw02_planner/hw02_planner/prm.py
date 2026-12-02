"""Probabilistic roadmap (PRM) over the configuration space."""
import numpy as np

from hw02_planner.cspace import is_free


def random_points_in_map(cspace, count, rng):
    """Uniform random (x, y) points over the whole map area, shape (count, 2)."""
    x_min, y_min = cspace.origin_x, cspace.origin_y
    x_max = x_min + cspace.width * cspace.resolution
    y_max = y_min + cspace.height * cspace.resolution
    xs = rng.uniform(x_min, x_max, count)
    ys = rng.uniform(y_min, y_max, count)
    return np.column_stack([xs, ys])


def sample_free_configurations(cspace, n_samples, rng, max_attempts=None, batch_size=500):
    """Rejection sampling of up to n_samples free configurations.

    Gives up after max_attempts draws, even if fewer points were found.
    Returns (samples, attempts).
    """
    if max_attempts is None:
        max_attempts = 20 * n_samples

    kept = []
    n_kept = 0
    attempts = 0
    while n_kept < n_samples and attempts < max_attempts:
        # draw in batches, the last one is cut so the budget is never exceeded
        count = min(batch_size, max_attempts - attempts)
        points = random_points_in_map(cspace, count, rng)
        attempts += count

        free = is_free(cspace, points[:, 0], points[:, 1])
        kept.append(points[free])
        n_kept += int(free.sum())

    samples = np.vstack(kept) if kept else np.empty((0, 2))
    return samples[:n_samples], attempts


def points_along_segment(p, q, step):
    """Points from p to q, both ends included, at most `step` metres apart. Shape (n, 2)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    length = np.linalg.norm(q - p)
    n = max(2, int(np.ceil(length / step)) + 1)
    s = np.linspace(0.0, 1.0, n)[:, None]
    # linear interpolation q(s) = (1 - s) * p + s * q
    return (1.0 - s) * p + s * q


def is_edge_free(cspace, p, q, step=None):
    """True if the whole straight segment p-q is in free space and inside the map."""
    if step is None:
        # quarter of a cell, so a cell can only be missed if the segment
        # crosses it for less than that
        step = cspace.resolution / 4
    points = points_along_segment(p, q, step)
    return bool(np.all(is_free(cspace, points[:, 0], points[:, 1])))