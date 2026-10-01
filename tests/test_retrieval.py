import pytest

from focusgraph.selector.retrieval import candidate_frames, frame_times, selected_clips


def test_strict_threshold_and_empty_tag():
    values = [0.0] * 90
    values[4] = 0.3
    values[5] = 1.0
    assert selected_clips(values, 0.3) == [5]
    assert selected_clips([]) == []
    assert selected_clips([0.0] * 90) == []


def test_coverage_and_timing():
    assert candidate_frames(list(range(90)), 901) == list(range(901))
    assert candidate_frames([0, 89], 900) == list(range(10)) + list(range(890, 900))
    assert frame_times([1, 2], 0.5) == [2.0, 4.0]
    assert frame_times([5], 1.0) == [5.0]


def test_invalid_values():
    with pytest.raises(ValueError):
        selected_clips([1.0])
    with pytest.raises(ValueError):
        candidate_frames([2, 1], 900)
