"""Train / held-out split for reconstruction segments."""

import numpy as np
import pytest

from avp.gs.split import holdout_split, segment_frames


def test_every_fourth_interior():
    s = holdout_split(10, every=4)
    np.testing.assert_array_equal(s.test, [2, 6])
    np.testing.assert_array_equal(s.train, [0, 1, 3, 4, 5, 7, 8, 9])


def test_endpoints_never_held_out():
    s = holdout_split(7, every=2, offset=0)
    np.testing.assert_array_equal(s.test, [2, 4])
    assert 0 in s.train and 6 in s.train


@pytest.mark.parametrize("n,every", [(81, 4), (81, 8), (5, 2), (100, 3)])
def test_partition(n, every):
    s = holdout_split(n, every=every)
    assert len(np.intersect1d(s.train, s.test)) == 0
    np.testing.assert_array_equal(np.sort(np.concatenate([s.train, s.test])), np.arange(n))
    assert np.all(np.diff(s.test) == every)  # evenly spaced
    assert len(s.test) >= (n - 2) // every - 1


def test_deterministic():
    a, b = holdout_split(81, 4), holdout_split(81, 4)
    np.testing.assert_array_equal(a.test, b.test)


@pytest.mark.parametrize("kw", [dict(n_frames=1), dict(n_frames=10, every=1), dict(n_frames=10, every=4, offset=4)])
def test_invalid(kw):
    with pytest.raises(ValueError):
        holdout_split(**kw)


def test_segment_frames_filters_and_sorts():
    avail = [10, 4, 0, 2, 8, 6, 12]
    np.testing.assert_array_equal(segment_frames(avail, 2, 8), [2, 4, 6, 8])
    np.testing.assert_array_equal(segment_frames(avail, 3, 3), [])
