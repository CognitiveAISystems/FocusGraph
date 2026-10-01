"""Regression checks for the batch-order discrepancy found in the real cache audit."""
import json

import numpy as np
import pytest

from focusgraph.cli import build_parser
from focusgraph.graphs.embeddings import prepare


def test_embedding_cli_uses_original_batch_size():
    args = build_parser().parse_args([
        'graph-embeddings', '--canonical-windows', 'windows.parquet',
        '--output-dir', 'cache', '--index-only'])
    assert args.batch_size == 512
    assert args.graphs is None


def test_canonical_row_order_controls_triplet_order(tmp_path):
    pa = pytest.importorskip('pyarrow')
    pq = pytest.importorskip('pyarrow.parquet')
    rows = []
    # Canonical order deliberately differs from lexicographic graph-file order.
    for segment in ('z_segment', 'a_segment'):
        for index in range(90):
            rows.append({'window_id': f'{segment}:{index}', 'segment_id': segment,
                         'window_index': index, 'obj': [segment, 'target'],
                         'pair': [[0, 1], [0, 1]] if index == 0 else [],
                         'rel': ['near', 'near'] if index == 0 else []})
    source = tmp_path / 'window_graphs.parquet'
    pq.write_table(pa.Table.from_pylist(rows), source)
    output = tmp_path / 'cache'
    metadata = prepare([], output, model_revision=None, index_only=True,
                       canonical_windows=source)
    texts = [json.loads(line) for line in (output / 'triplet_texts.jsonl').read_text().splitlines()]
    assert texts == ['z_segment near target', 'a_segment near target']
    assert (output / 'window_ids.txt').read_text().splitlines() == [r['window_id'] for r in rows]
    offsets = np.load(output / 'window_triplet_offsets.npy')
    assert len(offsets) == 181
    assert np.count_nonzero(np.diff(offsets) == 0) == 178
    assert metadata['batch_size'] == 512
    assert metadata['window_order'] == 'canonical parquet row order'
    assert len(metadata['triplet_texts_sha256']) == 64

    rows[-1]['window_id'] = rows[0]['window_id']
    pq.write_table(pa.Table.from_pylist(rows), source)
    with pytest.raises(ValueError, match='duplicate'):
        prepare([], tmp_path / 'invalid', model_revision=None, index_only=True,
                canonical_windows=source)
