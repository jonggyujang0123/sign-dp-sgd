# /bin/bash

METHOD="$1"
EXP="$2"
# all, batch, eps, model 
GID="$3"

if [ "$METHOD" = "logistic" ]; then
	CONFIGS="configs/sign_dp_lo_sgd.yml"
elif [ "$METHOD" = "gaussian" ]; then
	CONFIGS="configs/sign_dp_sgd.yml"
else
	CONFIGS="
	configs/sign_dp_lo_sgd.yml
	configs/sign_dp_sgd.yml
	"
fi


# CONFIGS="
# configs/sign_dp_lo_sgd.yml
# configs/sign_dp_sgd.yml
# "

echo "==================== MNIST ===================="
echo "==================== BATCH_SIZE =============="
echo "==============================================="


if [ "$EXP" = "all" ] || [ "$EXP" = "batch" ]; then
	for config in $CONFIGS;	do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --batch-size 16 --decay "16,18"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --batch-size 32
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --batch-size 64
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --batch-size 128
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --batch-size 256
	done
fi

echo "==================== MNIST ===================="
echo "==================== epsilon =============="
echo "==============================================="

EPS="
0.5
1.0
2.0
3.0
4.0
5.0
6.0
7.0
8.0
9.0
10.0
"

if [ "$EXP" = "all" ] || [ "$EXP" = "eps" ]; then
	for config in $CONFIGS; do
		for eps in $EPS; do
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --epsilon $eps
		done
	done
fi


echo "==================== MNIST ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model resnet10 --lr 0.0003
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model resnet18 --lr 0.0003
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model resnet34 --batch-size 32 --lr 0.0003 --clip-grad 1.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg11
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg13
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg16
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg19 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model ViT_B_16 --batch-size 8 --img-size 224
	done
fi
