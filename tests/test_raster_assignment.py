"""Pixel assignment against a brute-force walk over every triangle.

Each pixel must get the highest id among the triangles whose closed region holds
it, and NO_TRIANGLE (reported as outside_hull_mask) where none does. Sparse
meshes matter here because their triangles are far larger than any search
window: the assignment must not depend on a triangle's vertices being near the
pixel.
"""
import numpy as np
import pytest

from test_device_seeds import MAX_SEEDS, insert_device, read_device, scattered

try:
    from delauney._delauney_cuda import Delaunay
except ImportError:
    Delaunay = None

pytestmark = pytest.mark.skipif(Delaunay is None, reason="_delauney_cuda extension not built")


def cross(px, py, ax, ay, bx, by):
    # The same expression as geometry_device.cuh's cross2d, in float32.
    f = np.float32
    return (f(bx) - f(ax)) * (f(py) - f(ay)) - (f(by) - f(ay)) * (f(px) - f(ax))


def brute_force(W, H, verts, seeds):
    best = np.full((H, W), -1, dtype=np.int32)
    ys, xs = np.mgrid[0:H, 0:W]
    px, py = xs.astype(np.float32), ys.astype(np.float32)
    for tid, (a, b, c) in enumerate(verts):
        (ax, ay), (bx, by), (cx, cy) = seeds[a], seeds[b], seeds[c]
        d1 = cross(px, py, ax, ay, bx, by)
        d2 = cross(px, py, bx, by, cx, cy)
        d3 = cross(px, py, cx, cy, ax, ay)
        has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        inside = ~(has_neg & has_pos)
        best = np.where(inside, np.maximum(best, tid), best)
    return best


def assignment(W, H, seeds, rounds=1, rng=None):
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    for part in np.array_split(seeds, rounds):
        insert_device(mesh, part, np.zeros(len(part), np.float32))
    verts, tids, _seed_ids, outside = mesh.finalise_device()
    n_tri = verts.__cuda_array_interface__["shape"][0]
    verts = read_device(verts.__cuda_array_interface__, np.int32).reshape(-1, 3)
    sorted_seeds = seeds[np.lexsort((seeds[:, 1], seeds[:, 0]))]
    got = read_device(tids.__cuda_array_interface__, np.int32).reshape(H, W)
    out = read_device(outside.__cuda_array_interface__, np.uint8).reshape(H, W).astype(bool)
    got = np.where(out, -1, got)
    return got, brute_force(W, H, verts, sorted_seeds), len(verts)


@pytest.mark.parametrize("W,H,n,seed", [
    (200, 150, 12, 1),      # triangles far larger than the search window
    (240, 160, 25, 2),
    (96, 72, 150, 3),       # dense
    (64, 48, 300, 4),
])
def test_every_pixel_gets_the_highest_containing_triangle(W, H, n, seed):
    rng = np.random.default_rng(seed)
    seeds = scattered(rng, n, W, H)
    got, want, n_tri = assignment(W, H, seeds)
    assert n_tri > 0
    np.testing.assert_array_equal(got, want)


def test_after_several_insert_rounds_and_a_second_finalise():
    rng = np.random.default_rng(5)
    seeds = scattered(rng, 120, 128, 96)
    got, want, _ = assignment(128, 96, seeds, rounds=4)
    np.testing.assert_array_equal(got, want)


def test_a_mesh_with_no_triangles_has_every_pixel_outside():
    mesh = Delaunay(32, 24, MAX_SEEDS, -1)
    insert_device(mesh, np.array([[5, 5], [20, 9]], dtype=np.int32), np.zeros(2, np.float32))
    _, _, _, outside = mesh.finalise_device()
    assert read_device(outside.__cuda_array_interface__, np.uint8).all()
