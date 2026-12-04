"""Unit tests for leafcheck.robust."""

from __future__ import annotations

import pytest

from leafcheck.robust import accept_rate, accepted_accuracy, choose_threshold


def test_accept_rate_and_accepted_accuracy() -> None:
    """Verify accept_rate and accepted_accuracy on a small synthetic array."""
    conf = [0.40, 0.55, 0.70, 0.85]
    correct = [0, 0, 1, 1]

    assert accept_rate(conf, 0.50) == pytest.approx(0.75)
    assert accept_rate(conf, 0.90) == pytest.approx(0.0)
    assert accept_rate([], 0.50) == 0.0

    assert accepted_accuracy(conf, correct, 0.50) == pytest.approx(2.0 / 3.0)
    assert accepted_accuracy(conf, correct, 0.70) == pytest.approx(1.0)
    assert accepted_accuracy(conf, correct, 0.90) is None


def test_choose_threshold_smallest_passing_and_none() -> None:
    """choose_threshold picks the smallest grid value with accepted_acc >= min_acc."""
    conf = [0.40, 0.55, 0.70, 0.85, 0.90]
    correct = [0, 0, 1, 1, 1]
    grid = [0.30, 0.50, 0.70, 0.80, 0.95]

    # At 0.30: 3/5 = 0.60; at 0.50: 3/4 = 0.75; at 0.70: 3/3 = 1.0 >= 0.995 -> 0.70 (not 0.80)
    assert choose_threshold(conf, correct, grid, min_acc=0.995) == pytest.approx(0.70)

    # Unsorted grid still picks the smallest passing threshold.
    assert choose_threshold(conf, correct, [0.80, 0.70, 0.50], min_acc=0.995) == pytest.approx(0.70)

    # When no threshold reaches min_acc (including empty acceptance at 0.95), return None.
    bad_correct = [0, 0, 0, 1, 0]
    assert choose_threshold(conf, bad_correct, grid, min_acc=0.995) is None
