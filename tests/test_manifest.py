from focusgraph.data.manifest import check_split_integrity


def test_split_leakage():
    result = check_split_integrity([
        {"video_id": "a", "split": "train"},
        {"video_id": "b", "split": "validation"},
        {"video_id": "a", "split": "validation"},
    ])
    assert result["cross_split_ids"] == ["a"]
    assert not result["valid"]
