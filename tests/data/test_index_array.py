from lenskit.data._ixarray import IndexedArray


def test_empty_array():
    a = IndexedArray([], [])
    assert len(a) == 0


def test_simple_array():
    a = IndexedArray(["a"], [1])
    assert len(a) == 1
    assert a[0] == 1
    assert a.get("a") == 1
