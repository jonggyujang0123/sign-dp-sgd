# /bin/bash

METHOD="$1"
EXP="$2"
# all, batch, eps, model 
GID="$3"

if [ "$METHOD" = "logistic" ]; then
	CONFIGS="configs/sign_dp_lo_sgd.yml"
elif [ "$METHOD" = "gaussian" ]; then
	CONFIGS="configs/sign_dp_sgd.yml"
elif [ "$METHOD" = "sgd" ]; then
	CONFIGS="configs/sign_sgd.yml"
elif [ "$METHOD" = "logistic_vote" ]; then
	CONFIGS="configs/sign_dp_lo_sgd_vote.yml"
elif [ "$METHOD" = "gaussian_vote" ]; then
	CONFIGS="configs/sign_dp_sgd_vote.yml"
elif [ "$METHOD" = "sgd_vote" ]; then
	CONFIGS="configs/sign_sgd_vote.yml"
elif [ "$METHOD" = "sgd_p" ]; then 
	CONFIGS="configs/sign_sgd_p.yml"
elif [ "$METHOD" = "sgd_p_vote" ]; then 
	CONFIGS="configs/sign_sgd_p_vote.yml"
else
	CONFIGS="
	configs/sign_dp_lo_sgd.yml
	configs/sign_dp_sgd.yml
	configs/sign_sgd.yml
	configs/sign_dp_lo_sgd_vote.yml
	configs/sign_dp_sgd_vote.yml
	configs/sign_sgd_vote.yml
	"
fi



# CONFIGS="
# configs/sign_dp_lo_sgd.yml
# configs/sign_dp_sgd.yml
# "



echo "==================== MNIST ===================="
echo "==================== epoch =============="
echo "==============================================="


if [ "$EXP" = "all" ] || [ "$EXP" = "epoch" ]; then
	for config in $CONFIGS;	do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 5 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 10
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 15 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 25 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 30 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 35 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 40 
	done
fi


echo "==================== MNIST ===================="
echo "==================== clip_grad =============="
echo "==============================================="


if [ "$EXP" = "all" ] || [ "$EXP" = "clip" ]; then
	for config in $CONFIGS;	do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 1.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 2.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 3.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 4.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 5.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 6.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 7.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 8.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 9.0
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --clip-grad 10.0
	done
fi

echo "==================== MNIST ===================="
echo "==================== Delta =============="
echo "==============================================="


if [ "$EXP" = "all" ] || [ "$EXP" = "delta" ]; then
	for config in $CONFIGS;	do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --delta 1e-4
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --delta 1e-6
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --delta 1e-7
	done
fi



echo "==================== MNIST ===================="
echo "==================== BATCH_SIZE =============="
echo "==============================================="



if [ "$EXP" = "all" ] || [ "$EXP" = "delta" ]; then
	for config in $CONFIGS;	do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --lot-size 100
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --lot-size 250
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --lot-size 500
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --lot-size 1000
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --lot-size 2000
	done
fi

echo "==================== MNIST ===================="
echo "==================== epsilon =============="
echo "==============================================="

EPS="
0.2
0.3
0.4
0.5
0.6
0.7
0.8
0.9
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
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model resnet10 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model resnet18
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model resnet34
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model resnet50
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg11
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg13
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg16
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 20 --model vgg19 
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset mnist --epochs 5 --model ViT-B_16 --batch-size 9 --img-size 224 --decay "4" --lot-size 45 --lr 0.0001 --gamma 0.31
	done
fi
