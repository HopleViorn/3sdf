conda activate py310
CUDA_VISIBLE_DEVICES=4,5 \
	python main.py \
	--batchsize_per_gpu 8 \
	--base_lr 1e-4 \
	--dataset_name sdf \
	--checkpoint_dir proj_log \
	--use_wandb \
	--ngpus 2