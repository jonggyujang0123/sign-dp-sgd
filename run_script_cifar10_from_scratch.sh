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

echo "==================== cifar10 ===================="
echo "==================== epsilon =============="
echo "==============================================="

EPS="
0.8
1.6
3.2
6.4
12.8
25.6
"

if [ "$EXP" = "all" ] || [ "$EXP" = "eps" ]; then
	for config in $CONFIGS; do
		for eps in $EPS; do
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet18 --epsilon $eps --batch-size 50 --lot-size 250 --epochs 60 --lr 0.001 --clip-grad 4.0 --scheduler CosineAnnealingLR
		done
	done
fi


echo "==================== cifar10 ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet10 --batch-size 50 --lot-size 250 --epochs 50 --lr 0.001 --clip-grad 4.0 --scheduler ExponentialLR --gamma 0.95
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet34 --batch-size 50 --lot-size 250 --epochs 100 --lr 0.001 --clip-grad 4.0 --decay "65, 90"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet50 --batch-size 25 --lot-size 250 --epochs 100 --lr 0.001 --clip-grad 4.0 --decay "65, 90"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg11 --batch-size 50 --lot-size 250 --epochs 100 --lr 0.0003 --clip-grad 4.0 --decay "65, 90"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg13 --batch-size 50 --lot-size 250 --epochs 100 --lr 0.0003 --clip-grad 4.0 --decay "65, 90"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg16 --batch-size 50 --lot-size 250 --epochs 100 --lr 0.0003 --clip-grad 4.0 --decay "65, 90"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg19 --batch-size 50 --lot-size 250 --epochs 50 --lr 0.0003 --clip-grad 0.1 --scheduler ExponentialLR --gamma 0.8
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model ViT_B_16 --batch-size 5 --lot-size 250 --epochs 5 --lr 0.001 --clip-grad 4.0 --decay "4" --gamma 0.31 --img-size 224
	done
fi
