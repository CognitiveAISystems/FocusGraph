#!/usr/bin/env bash
# Four caption-alignment steps and two full-parameter GeLM optimizer steps.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: $0 EXTRACTED_TRAINING_ARCHIVE MULTIHOP_ANNOTATIONS_DIR OUTPUT_DIR" >&2
  exit 2
fi
TASK_DATA=$(realpath "$1")
TASK_ANNOTATIONS=$(realpath "$2")
mkdir -p "$3"
TASK_OUTPUT=$(realpath "$3")
TASK_HASH=$(cat "$TASK_DATA/corpus/dataset_hash.txt")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}

focusgraph graph-embeddings \
  --canonical-windows "$TASK_DATA/corpus/window_graphs.parquet" \
  --model-revision 45bb4654a4d5aaff24dd11d4781fa46d39bf8c13 \
  --dataset-hash "$TASK_HASH" --device cuda:0 \
  --output-dir "$TASK_OUTPUT/triplet_cache"
torchrun --standalone --nproc_per_node=2 \
  -m focusgraph.selector.train_focusgraph_caption_then_selector_dp \
  --caption-only --caption-examples 8 --per-device-batch-size 1 \
  --accumulation 1 --seed 17 \
  --corpus-dir "$TASK_DATA/corpus" --triplet-cache-dir "$TASK_OUTPUT/triplet_cache" \
  --exclude-video-uids-file "$TASK_DATA/hourvideo_dev_video_uids.txt" \
  --expected-exclusion-list-size 50 --output-dir "$TASK_OUTPUT/alignment"
torchrun --standalone --nproc_per_node=2 \
  -m focusgraph.selector.train_focusgraph_gelm \
  --graph-input modernbert --caption-checkpoint "$TASK_OUTPUT/alignment/caption_aligned" \
  --corpus-dir "$TASK_DATA/corpus" --triplet-cache-dir "$TASK_OUTPUT/triplet_cache" \
  --expected-dataset-hash "$TASK_HASH" \
  --train-json "$TASK_ANNOTATIONS/train_annotations.json" \
  --validation-json "$TASK_ANNOTATIONS/MultiHop-EgoQA.json" \
  --exclude-video-uids-file "$TASK_DATA/hourvideo_dev_video_uids.txt" \
  --expected-exclusion-list-size 50 --stop-after-optimizer-steps 2 \
  --per-device-train-batch-size 1 --gradient-accumulation-steps 1 --warmup-ratio 0 \
  --deepspeed "$(focusgraph config-path zero3_gelm_cpu_offload)" \
  --dataloader-num-workers 0 --seed 17 --output-dir "$TASK_OUTPUT/gelm"
