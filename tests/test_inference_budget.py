import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('pyarrow')

from focusgraph.selector.evaluate_focusgraph_gelm_findingdory import make_batch


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text, **kwargs):
        return {'input_ids': [1, 3]}


def test_hourvideo_budget_preserves_window_feature_correspondence(tmp_path):
    counts = np.array([4, 2] + [0] * 88, dtype=np.int64)
    features = np.repeat(np.arange(6, dtype=np.float16)[:, None], 1024, axis=1)
    cache = tmp_path / 'features.npz'
    np.savez(cache, counts=counts, features=features)
    # 185 fixed tokens + 4 graph tokens + 10 reserved generation tokens.
    batch = make_batch(Tokenizer(), 'question', cache, 199, trim_to_fit=True, reserve_tokens=10)
    assert batch['window_triplet_counts'][0].tolist() == [2, 2] + [0] * 88
    assert batch['graph_features'][0, :, 0].tolist() == [0, 1, 4, 5]
    assert batch['triplet_budget']['tokens_including_reserve'] == 199
    assert batch['triplet_budget']['dropped_triplets'] == 2
    with pytest.raises(ValueError, match='exceeding'):
        make_batch(Tokenizer(), 'question', cache, 199, reserve_tokens=10)
    with pytest.raises(ValueError, match='one triplet'):
        make_batch(Tokenizer(), 'question', cache, 196, trim_to_fit=True, reserve_tokens=10)
