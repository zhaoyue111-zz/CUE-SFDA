mkdir -p outputs/p3a_refreshed_views

CUDA_VISIBLE_DEVICES=0,1 \
python scripts/prepare_p3a_refreshed_views.py \
  --gpu-id 0 --devices 0 1 \
  > outputs/p3a_refreshed_views/gpu0.log 2>&1 &

CUDA_VISIBLE_DEVICES=0,1 \
python scripts/prepare_p3a_refreshed_views.py \
  --gpu-id 1 --devices 0 1 \
  > outputs/p3a_refreshed_views/gpu1.log 2>&1 &

wait