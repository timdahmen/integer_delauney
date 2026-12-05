"""nearest_prior_distance against a numpy walk over the mesh's edge list.

For each of the first n_frame seeds p, the answer is the shortest edge to a
neighbour q that counts as prior: q < p (inserted earlier in the same frame) or
q >= n_frame (retained history). A seed with no such neighbour reports -1.
"""
import numpy as np
import pytest

from test_device_seeds import (
    DeviceArray, H, MAX_SEEDS, W, insert_device, read_device, scattered)

try:
    from delauney._delauney_cuda import Delaunay
except ImportError:
    Delaunay = None

pytestmark = pytest.mark.skipif(Delaunay is None, reason="_delauney_cuda extension not built")


def reference(mesh, n_frame):
    seeds = mesh.get_seeds().astype(np.float64)
    out = np.full(n_frame, np.inf)
    for a, b in mesh.get_edges():
        a, b = int(min(a, b)), int(max(a, b))
        if a >= n_frame:
            continue
        d = float(np.float32(np.hypot(*(seeds[a] - seeds[b]))))
        target = b if b < n_frame else a
        out[target] = min(out[target], d)
    out[~np.isfinite(out)] = -1.0
    return out.astype(np.float32)


def build(rng, n_frame, n_history, w=W, h=H):
    pts = scattered(rng, n_frame + n_history, w, h)
    n_frame = min(n_frame, len(pts) if n_history == 0 else len(pts) // 2)
    mesh = Delaunay(w, h, MAX_SEEDS, -1)
    insert_device(mesh, pts[:n_frame], np.zeros(n_frame, np.float32))
    if len(pts) > n_frame:
        insert_device(mesh, pts[n_frame:], np.zeros(len(pts) - n_frame, np.float32))
    return mesh, n_frame


def result(mesh, n_frame):
    view = mesh.nearest_prior_distance(n_frame)
    return read_device(view.__cuda_array_interface__, np.float32)


@pytest.mark.parametrize("seed,n_frame,n_history", [
    (1, 60, 40), (2, 120, 0), (3, 30, 150), (4, 200, 100), (5, 8, 8)])
def test_matches_the_edge_list_walk(seed, n_frame, n_history):
    mesh, n_frame = build(np.random.default_rng(seed), n_frame, n_history)
    np.testing.assert_array_equal(result(mesh, n_frame), reference(mesh, n_frame))


def test_the_first_seed_of_a_frame_has_no_earlier_frame_neighbour_without_history():
    mesh, n_frame = build(np.random.default_rng(6), 80, 0)
    got = result(mesh, n_frame)
    assert got[0] == -1.0
    assert (got[-10:] > 0).all(), "late seeds always have an earlier neighbour"


def test_after_finalise_and_a_further_insert():
    rng = np.random.default_rng(7)
    mesh, n_frame = build(rng, 70, 30)
    mesh.finalise_device()
    np.testing.assert_array_equal(result(mesh, n_frame), reference(mesh, n_frame))
    extra = scattered(rng, 40)
    extra = extra[~(extra[:, None, :] == mesh.get_seeds()[None]).all(-1).any(1)]
    insert_device(mesh, extra, np.zeros(len(extra), np.float32))
    np.testing.assert_array_equal(result(mesh, n_frame), reference(mesh, n_frame))


def test_zero_frame_points_is_a_no_op():
    mesh, _ = build(np.random.default_rng(8), 20, 20)
    mesh.nearest_prior_distance(0)
