#!/usr/bin/env python3
"""Extract HourVideo dev windows using the HourVideo-disjoint GeLM checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def load_inputs(annotations, graph_dir, denylist, checkpoint):
    data = json.loads(annotations.read_text())
    uids = set(denylist.read_text().split())
    assert len(data) == 50 and set(data) == uids, 'dev/denylist mismatch'
    config = json.loads((checkpoint.parent / 'focusgraph_gelm_config.json').read_text())
    trainer = json.loads((checkpoint.parent / 'trainer_state.json').read_text())
    assert config['excluded_video_uids_sha256'] == digest(denylist)
    assert config['post_filter_overlap'] is False
    assert config['graph_input'] == 'modernbert'
    assert trainer['global_step'] == 750
    graphs, rows = {}, []
    for uid, video in data.items():
        graph = json.loads((graph_dir / f'{uid}.json').read_text())
        windows = graph['windows']
        assert graph['policy'] == 'HV90' and len(windows) == 90
        end = 0.0
        for i, window in enumerate(windows):
            start, stop = window['window_start_sec'], window['window_end_sec']
            assert window['window_index'] == i
            assert math.isfinite(start) and math.isfinite(stop) and start == end < stop
            assert start == window['original_source_start_frame'] / graph['fps']
            assert stop == window['original_source_end_frame'] / graph['fps']
            end = stop
        graphs[uid] = windows
        for q in video['benchmark_dataset']:
            assert q['video_uid'] == uid and q['question'].strip()
            rows.append(q)
    assert len(rows) == 1182 and len({q['qid'] for q in rows}) == 1182
    return rows, graphs, config


def selected_intervals(windows, indices):
    """Merge only adjacent selected windows; bounds are half-open seconds."""
    intervals = []
    for i in indices:
        start, end = windows[i]['window_start_sec'], windows[i]['window_end_sec']
        if intervals and intervals[-1][1] == start:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    return intervals


def main():
    p = argparse.ArgumentParser()
    for name in ('checkpoint', 'annotations', 'graph-dir', 'denylist', 'output-dir'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--modernbert-revision', required=True)
    p.add_argument('--max-new-tokens', type=int, default=192)
    p.add_argument('--model-max-length', type=int, default=8192)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--video-id', help='Restrict inference to one dev video after validating the full dev inputs')
    args = p.parse_args()
    rows, graphs, config = load_inputs(args.annotations, args.graph_dir, args.denylist, args.checkpoint)
    if args.video_id:
        if args.video_id not in graphs:
            p.error('requested video is absent from the HourVideo dev split')
        rows = [row for row in rows if row['video_uid'] == args.video_id]
        graphs = {args.video_id: graphs[args.video_id]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {
        'schema': 'focusgraph.hourvideo-dev-retrieval.v1',
        'checkpoint': str(args.checkpoint), 'optimizer_step': 750,
        'checkpoint_config': config, 'annotations_sha256': digest(args.annotations),
        'denylist_sha256': digest(args.denylist),
        'graph_sha256': {uid: digest(args.graph_dir / f'{uid}.json') for uid in graphs},
        'question_input': 'question only', 'rows': len(rows), 'videos': len(graphs),
        'saliency_factor': 0.7, 'similarity_factor': 0.1,
        'intervals': 'half-open seconds; merge adjacent selected windows only',
        'invalid_tags': 'empty selection, no fallback',
        'seed': args.seed, 'max_new_tokens': args.max_new_tokens,
        'modernbert_revision': args.modernbert_revision,
        'model_max_length': args.model_max_length,
        'triplet_limit': 'largest common per-window cap fitting each question; first triplets in stable order; reserve max_new_tokens',
        'source_sha256': {p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
    }
    protocol_path = args.output_dir / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Existing output uses a different protocol')
    save(protocol_path, protocol)
    print(f'preflight passed: {len(rows)} questions, {len(graphs)} videos, step 750', flush=True)
    if args.preflight_only:
        return

    import numpy as np
    import torch
    from .evaluate_focusgraph_gelm_findingdory import (
        prepare_embedding_cache, make_batch, scores_to_window_indices,
    )
    from .evaluate_focusgraph_gelm_combined import (
        load_checkpoint, to_device, generate_answer, generated_grounding,
    )
    assert torch.cuda.device_count() == 1, 'Exactly one GPU required'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    started = time.time()
    cache = args.output_dir / 'modernbert_cache'
    cache_meta = prepare_embedding_cache(args.graph_dir, cache, sorted(graphs), 'cuda:0', 256, 'modernbert', 64, args.modernbert_revision)
    save(args.output_dir / 'embedding_metadata.json', cache_meta)
    model, tokenizer = load_checkpoint(args.checkpoint, torch.device('cuda:0'))
    tokenizer.model_max_length = args.model_max_length
    result_dir = args.output_dir / 'results'
    result_dir.mkdir(exist_ok=True)
    results = []
    for ordinal, row in enumerate(rows, 1):
        uid, qid = row['video_uid'], row['qid']
        path = result_dir / f'{qid}.json'
        if path.exists():
            result = json.loads(path.read_text())
            assert result['qid'] == qid and result['question'] == row['question']
        else:
            batch = to_device(make_batch(tokenizer, row['question'], cache / f'{uid}.npz', args.model_max_length, trim_to_fit=True, reserve_tokens=args.max_new_tokens), torch.device('cuda:0'))
            ids, text = generate_answer(model, tokenizer, batch, args.max_new_tokens)
            grounding = generated_grounding(model, batch, ids, text)
            result = {
                'qid': qid, 'video_uid': uid, 'question': row['question'], 'task': row['task'],
                'canary': row['canary'],
                'triplet_budget': batch['triplet_budget'],
                'generated_answer': text, 'generated_tokens': len(ids),
                'valid_tags': grounding['valid_tags'], 'query_count': grounding['query_count'],
                'reference_timestamps': row['relevant_timestamps'],
            }
            for method, factor in [('saliency', 0.7), ('similarity', 0.1)]:
                scores = grounding[method + '_scores']
                selected = scores_to_window_indices(scores, factor)
                result[method] = {
                    'scores_90': scores, 'window_indices': selected,
                    'windows': [{'window_index': i, 'start_sec': graphs[uid][i]['window_start_sec'],
                                 'end_sec': graphs[uid][i]['window_end_sec']} for i in selected],
                    'intervals_sec': selected_intervals(graphs[uid], selected),
                }
            save(path, result)
        results.append(result)
        if ordinal == 1 or ordinal % 10 == 0 or ordinal == len(rows):
            save(args.output_dir / 'progress.json', {'completed': ordinal, 'total': len(rows), 'elapsed_seconds': time.time() - started})
            print(f'extracted={ordinal}/{len(rows)} qid={qid} tags={result["valid_tags"]}', flush=True)
    temporary = args.output_dir / 'predictions.jsonl.tmp'
    with temporary.open('w') as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(args.output_dir / 'predictions.jsonl')
    summary = {'complete': True, 'rows': len(results), 'videos': len(graphs),
               'valid_tags_rate': sum(r['valid_tags'] for r in results) / len(results),
               'elapsed_seconds': time.time() - started}
    summary['truncation'] = {'questions_truncated': sum(r['triplet_budget']['dropped_triplets'] > 0 for r in results),
                             'max_dropped_triplets': max(r['triplet_budget']['dropped_triplets'] for r in results),
                             'max_tokens_including_reserve': max(r['triplet_budget']['tokens_including_reserve'] for r in results)}
    for method in ('saliency', 'similarity'):
        counts = [len(r[method]['window_indices']) for r in results]
        summary[method] = {'mean_selected_windows': float(np.mean(counts)),
                           'empty_selections': counts.count(0),
                           'mean_selected_seconds': float(np.mean([sum(b-a for a,b in r[method]['intervals_sec']) for r in results]))}
    save(args.output_dir / 'summary.json', summary)
    (args.output_dir / 'RESULTS.md').write_text('# HourVideo dev: FocusGraph-GeLM retrieval\n\n'
        'HourVideo-disjoint, final step 750; one GPU.\n\n'
        'Question-only input. Saliency > 0.7 × max; similarity > 0.1 × max. '
        'Intervals are half-open seconds. Invalid tags produce empty selections. Context 8192; common per-window triplet cap, 192 generation tokens reserved.\n\n'
        '```json\n' + json.dumps(summary, indent=2) + '\n```\n\n'
        'This is extraction coverage, not downstream QA accuracy. See protocol.json for provenance, '
        'predictions.jsonl for scores and intervals, results/ for resumable per-question outputs.\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
