"""Tests for the device-resident seed API: insert_deferred_device,
in_circumsphere_device, read_seeds_device, sorted_seeds_device and
seed_occupancy.

Each is the device-input counterpart of something the host API already does, so
the bar is exact agreement with the host path on an identically seeded mesh.
Device memory is made and read back through ctypes and cudart, as
test_finalise_device.py does -- this project has no cupy/torch dependency.
"""
import ctypes
import ctypes.util

import numpy as np
import pytest


def _cuda_available() -> bool:
    try:
        from delauney import _delauney_cuda  # noqa: F401
        return True
    except ImportError:
        return False


def _load_cudart():
    for name in ("cudart64_13.dll", "cudart64_12.dll", "libcudart.so"):
        path = ctypes.util.find_library(name) or name
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


pytestmark = pytest.mark.skipif(
    not _cuda_available(), reason="_delauney_cuda extension not built or no CUDA device")

if _cuda_available():
    from delauney._delauney_cuda import Delaunay

_CUDART = _load_cudart() if _cuda_available() else None
W, H, MAX_SEEDS = 64, 48, 512


class DeviceArray:
    """A cudaMalloc'd array exposing __cuda_array_interface__, writable."""

    def __init__(self, host=None, count=None, dtype=None):
        if host is not None:
            host = np.ascontiguousarray(host)
            dtype, count = host.dtype, host.size
        self.dtype, self.count = np.dtype(dtype), int(count)
        self.ptr = ctypes.c_void_p()
        nbytes = max(self.count * self.dtype.itemsize, 1)
        assert _CUDART.cudaMalloc(ctypes.byref(self.ptr), ctypes.c_size_t(nbytes)) == 0
        if host is not None and self.count:
            assert _CUDART.cudaMemcpy(self.ptr, host.ctypes.data_as(ctypes.c_void_p),
                                      ctypes.c_size_t(host.nbytes), ctypes.c_int(1)) == 0

    def __del__(self):
        if _CUDART is not None and self.ptr:
            _CUDART.cudaFree(self.ptr)

    @property
    def __cuda_array_interface__(self):
        return {"shape": (self.count,), "typestr": self.dtype.str,
                "data": (self.ptr.value, False), "strides": None, "version": 3}

    def read(self):
        return read_device(self.__cuda_array_interface__, self.dtype)


def read_device(cai, dtype):
    out = np.empty(cai["shape"][0], dtype=dtype)
    if out.size:
        rc = _CUDART.cudaMemcpy(out.ctypes.data_as(ctypes.c_void_p),
                                ctypes.c_void_p(cai["data"][0]),
                                ctypes.c_size_t(out.nbytes), ctypes.c_int(2))
        assert rc == 0
    return out


def scattered(rng, n, w=W, h=H):
    xy = np.unique(np.stack([rng.integers(0, w, n), rng.integers(0, h, n)], axis=1), axis=0)
    xy = xy[rng.permutation(len(xy))]
    return xy.astype(np.int32)


def insert_device(mesh, xy, values=None):
    xs = DeviceArray(np.ascontiguousarray(xy[:, 0], dtype=np.int32))
    ys = DeviceArray(np.ascontiguousarray(xy[:, 1], dtype=np.int32))
    vs = None if values is None else DeviceArray(np.asarray(values, dtype=np.float32))
    mesh.insert_deferred_device(xs, ys, vs, len(xy))


def test_device_insert_builds_the_same_mesh_as_the_host_insert():
    rng = np.random.default_rng(1)
    first, second = scattered(rng, 60), scattered(rng, 40)
    second = second[~(second[:, None, :] == first[None, :, :]).all(-1).any(1)]
    vals = rng.random(len(first) + len(second)).astype(np.float32)

    host = Delaunay(W, H, MAX_SEEDS, -1)
    host.insert_deferred(first, vals[:len(first)])
    host.insert_deferred(second, vals[len(first):])
    dev = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(dev, first, vals[:len(first)])
    insert_device(dev, second, vals[len(first):])

    np.testing.assert_array_equal(dev.get_seeds(), host.get_seeds())
    np.testing.assert_array_equal(dev.get_values(), host.get_values())
    np.testing.assert_array_equal(np.sort(dev.get_triangles(), axis=1),
                                  np.sort(host.get_triangles(), axis=1))
    for a, b in zip(dev.finalise(as_arrays=True), host.finalise(as_arrays=True)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("bad, message", [
    (np.array([[1, 1], [W, 3]], dtype=np.int32), "out of bounds"),
    (np.array([[1, 1], [-1, 3]], dtype=np.int32), "out of bounds"),
    (np.array([[1, 1], [2, H]], dtype=np.int32), "out of bounds"),
    (np.array([[5, 5], [6, 6], [5, 5]], dtype=np.int32), "within batch"),
])
def test_rejected_batches_raise_and_leave_the_mesh_unchanged(bad, message):
    rng = np.random.default_rng(2)
    base = scattered(rng, 30)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, base, np.zeros(len(base), np.float32))
    with pytest.raises(ValueError, match=message):
        insert_device(mesh, bad, np.zeros(len(bad), np.float32))
    assert mesh.seed_count == len(base)
    np.testing.assert_array_equal(mesh.get_seeds(), base)
    # The claims of the rejected batch were released: a pixel it named inserts.
    free = next((x, y) for x in range(W) for y in range(H)
                if not (base == [x, y]).all(1).any())
    insert_device(mesh, np.array([free], dtype=np.int32), np.zeros(1, np.float32))
    assert mesh.seed_count == len(base) + 1


def test_a_seed_that_already_exists_is_rejected_and_the_mesh_still_works():
    rng = np.random.default_rng(3)
    base = scattered(rng, 30)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, base)
    again = np.vstack([[[W - 1, H - 1]], base[:1]]).astype(np.int32)
    assert not (base == [W - 1, H - 1]).all(1).any()
    with pytest.raises(ValueError, match="already exists"):
        insert_device(mesh, again)
    assert mesh.seed_count == len(base)
    free = next((x, y) for x in range(W) for y in range(H)
                if not (base == [x, y]).all(1).any())
    insert_device(mesh, np.array([free], dtype=np.int32))
    assert mesh.seed_count == len(base) + 1


def test_exceeding_capacity_raises():
    mesh = Delaunay(W, H, 10, -1)
    with pytest.raises(ValueError, match="max_seeds"):
        insert_device(mesh, scattered(np.random.default_rng(4), 40))


def test_reset_clears_the_occupancy_so_a_seed_can_be_reinserted():
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    xy = scattered(np.random.default_rng(5), 20)
    insert_device(mesh, xy)
    mesh.reset()
    insert_device(mesh, xy)
    assert mesh.seed_count == len(xy)


def test_seed_occupancy_marks_each_seed_with_its_insertion_id_plus_one():
    rng = np.random.default_rng(6)
    xy = scattered(rng, 50)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, xy[:30])
    insert_device(mesh, xy[30:])
    occ = read_device(mesh.seed_occupancy().__cuda_array_interface__, np.int32).reshape(H, W)
    expected = np.zeros((H, W), np.int32)
    expected[xy[:, 1], xy[:, 0]] = np.arange(len(xy)) + 1
    np.testing.assert_array_equal(occ, expected)


def test_sorted_seeds_are_in_x_then_y_order_and_match_the_ranks():
    rng = np.random.default_rng(7)
    xy = scattered(rng, 200)
    vals = rng.random(len(xy)).astype(np.float32)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, xy, vals)
    mesh.finalise_device()
    sx, sy, sv = (read_device(v.__cuda_array_interface__, dt)
                  for v, dt in zip(mesh.sorted_seeds_device(), (np.int32, np.int32, np.float32)))
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    np.testing.assert_array_equal(sx, xy[order, 0])
    np.testing.assert_array_equal(sy, xy[order, 1])
    np.testing.assert_array_equal(sv, vals[order])
    rank = np.asarray(mesh.sorted_rank)
    np.testing.assert_array_equal(rank[order], np.arange(len(xy)))


def test_sorted_seeds_follow_later_inserts():
    rng = np.random.default_rng(8)
    xy = scattered(rng, 120)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, xy[:50], np.arange(50, dtype=np.float32))
    mesh.finalise_device()
    insert_device(mesh, xy[50:], np.arange(50, len(xy), dtype=np.float32))
    mesh.finalise_device()
    sx, sy, sv = (read_device(v.__cuda_array_interface__, dt)
                  for v, dt in zip(mesh.sorted_seeds_device(), (np.int32, np.int32, np.float32)))
    order = np.lexsort((xy[:, 1], xy[:, 0]))
    np.testing.assert_array_equal(sx, xy[order, 0])
    np.testing.assert_array_equal(sv, np.arange(len(xy), dtype=np.float32)[order])


def test_sorted_seeds_of_a_mesh_without_values_have_no_values_view():
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, scattered(np.random.default_rng(9), 20))
    mesh.finalise_device()
    assert mesh.sorted_seeds_device()[2] is None


def test_stale_sorted_views_raise_after_another_insert():
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, np.array([[1, 1], [5, 9], [20, 3], [30, 30]], dtype=np.int32))
    mesh.finalise_device()
    sx = mesh.sorted_seeds_device()[0]
    insert_device(mesh, np.array([[40, 40]], dtype=np.int32))
    with pytest.raises(RuntimeError, match="stale"):
        sx.__cuda_array_interface__


def test_read_seeds_device_returns_insertion_order_ranges():
    rng = np.random.default_rng(10)
    xy = scattered(rng, 80)
    vals = rng.random(len(xy)).astype(np.float32)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, xy[:50], vals[:50])
    insert_device(mesh, xy[50:], vals[50:])
    out_x, out_y = DeviceArray(count=30, dtype=np.int32), DeviceArray(count=30, dtype=np.int32)
    out_v = DeviceArray(count=30, dtype=np.float32)
    mesh.read_seeds_device(20, 30, out_x, out_y, out_v)
    np.testing.assert_array_equal(out_x.read(), xy[20:50, 0])
    np.testing.assert_array_equal(out_y.read(), xy[20:50, 1])
    np.testing.assert_array_equal(out_v.read(), vals[20:50])


def test_read_seeds_device_rejects_a_range_beyond_the_inserted_seeds():
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, scattered(np.random.default_rng(11), 10))
    buf = DeviceArray(count=100, dtype=np.int32)
    with pytest.raises(ValueError):
        mesh.read_seeds_device(0, 99, buf, buf, None)


@pytest.mark.parametrize("n_seeds, n_query", [(40, 300), (150, 500)])
def test_in_circumsphere_device_matches_the_host_query(n_seeds, n_query):
    rng = np.random.default_rng(n_seeds)
    xy = scattered(rng, n_seeds)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    insert_device(mesh, xy)

    q = np.stack([rng.integers(0, W, n_query), rng.integers(0, H, n_query)], axis=1).astype(np.int32)
    t = rng.uniform(0.0, 12.0, n_query)
    want_mask, want_tid = mesh.in_circumsphere(q, t)

    mask, tid = mesh.in_circumsphere_device(
        DeviceArray(q[:, 0].copy()), DeviceArray(q[:, 1].copy()), DeviceArray(t), n_query)
    np.testing.assert_array_equal(read_device(mask.__cuda_array_interface__, np.uint8).astype(bool),
                                  want_mask)
    np.testing.assert_array_equal(read_device(tid.__cuda_array_interface__, np.int32), want_tid)


def test_in_circumsphere_device_on_an_empty_mesh_finds_nothing():
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    q = np.array([[1, 2], [3, 4]], dtype=np.int32)
    mask, tid = mesh.in_circumsphere_device(
        DeviceArray(q[:, 0].copy()), DeviceArray(q[:, 1].copy()),
        DeviceArray(np.zeros(2)), 2)
    assert not read_device(mask.__cuda_array_interface__, np.uint8).any()
    assert (read_device(tid.__cuda_array_interface__, np.int32) == -1).all()


def test_in_circumsphere_device_rejects_more_queries_than_max_seeds():
    mesh = Delaunay(W, H, 8, -1)
    insert_device(mesh, np.array([[1, 1], [5, 9], [20, 3], [30, 30]], dtype=np.int32))
    q = DeviceArray(np.zeros(9, np.int32))
    with pytest.raises(ValueError):
        mesh.in_circumsphere_device(q, q, DeviceArray(np.zeros(9)), 9)


def test_select_midpoints_device_matches_the_host_selection():
    rng = np.random.default_rng(31)
    pts = scattered(rng, 300)
    vals = rng.random(len(pts)).astype(np.float32) * 100.0
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    mesh.insert_deferred(pts, vals)

    want = mesh.select_midpoints(2.0, 120)
    xs = DeviceArray(count=120, dtype=np.int32)
    ys = DeviceArray(count=120, dtype=np.int32)
    keys = mesh.select_midpoints_device(2.0, 120, 0.0, xs, ys)

    assert len(keys) == len(want) > 0
    np.testing.assert_array_equal(xs.read()[:len(keys)], want[:, 0])
    np.testing.assert_array_equal(ys.read()[:len(keys)], want[:, 1])
    np.testing.assert_array_equal(keys, want[:, 1] * W + want[:, 0])


def test_select_midpoints_device_returns_nothing_when_nothing_is_eligible():
    rng = np.random.default_rng(32)
    pts = scattered(rng, 50)
    mesh = Delaunay(W, H, MAX_SEEDS, -1)
    mesh.insert_deferred(pts, np.zeros(len(pts), np.float32))
    xs, ys = DeviceArray(count=10, dtype=np.int32), DeviceArray(count=10, dtype=np.int32)
    assert len(mesh.select_midpoints_device(2.0, 10, 0.0, xs, ys)) == 0
