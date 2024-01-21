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
0.5
1.0
2.0
4.0
8.0
"

if [ "$EXP" = "all" ] || [ "$EXP" = "eps" ]; then
	for config in $CONFIGS; do
		for eps in $EPS; do
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet18 --epochs 200 --epsilon $eps --clip-grad 3.0 --decay "80,120" --lr 0.0003
		done
	done
fi


echo "==================== cifar10 ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 200 --model resnet11 --clip-grad 3.0 --lr 0.0003 --decay "80,120"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 200 --model resnet34 --clip-grad 3.0 --batch-size 32 --lr 0.0003 --decay "80,120"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 200 --model vgg11 --clip-grad 3.0 --lr 0.0003 --decay "80,120"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 200 --model vgg13 --clip-grad 3.0 --lr 0.0003 --decay "80,120"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 200 --model vgg16 --clip-grad 3.0 --lr 0.0003 --decay "80,120"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 200 --model vgg19 --clip-grad 3.0 --lr 0.0003 --decay "80,120"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 200 --model ViT_B_16 --batch-size 8 --img-size 224 --clip-grad 3.0 --lr 0.0003 --decay "80,120"
	done
fi
