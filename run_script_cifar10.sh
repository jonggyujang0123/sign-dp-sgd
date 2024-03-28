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
	configs/sign_sgd_p.yml
	configs/sign_sgd_p_vote.yml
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
			# if [ "$eps" = "0.2" ]; then
			# 	CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet18 --epsilon $eps --batch-size 50 --lot-size 250 --epochs 10 --lr 0.003 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.95 #--decay "45"
			# else
			# fi
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet18 --batch-size 20 --lot-size 100 --epochs 15 --lr 0.002 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.9 --img-size 128 --epsilon $eps #--decay "45"	
			
		done
	done
fi


echo "==================== cifar10 ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet10 --batch-size 50 --lot-size 100 --epochs 15 --lr 0.002 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.985 #--decay "45"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet18 --batch-size 20 --lot-size 100 --epochs 15 --lr 0.002 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.9 --img-size 128 #--decay "45"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet34 --batch-size 20 --lot-size 100 --epochs 15 --lr 0.002 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.9 --img-size 128 #--decay "45"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet50 --batch-size 20 --lot-size 100 --epochs 15 --lr 0.002 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.9 --img-size 128 #--decay "45"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg11 --batch-size 25 --lot-size 100 --epochs 100 --lr 0.0006 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.985 --img-size 224 #--decay "45"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg13 --batch-size 50 --lot-size 100 --epochs 15 --lr 0.001 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.985 #--decay "45"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg16 --batch-size 50 --lot-size 100 --epochs 15 --lr 0.001 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.985 #--decay "45"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model vgg19 --batch-size 50 --lot-size 100 --epochs 15 --lr 0.001 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.985 #--decay "45"
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 5 --model ViT-B_16 --batch-size 9 --lot-size 45 --epochs 5 --lr 0.001 --clip-grad 3.0 --decay "4" --gamma 0.31 --img-size 224
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 5 --model ViT-B_32 --batch-size 9 --lot-size 45 --epochs 5 --lr 0.001 --clip-grad 3.0 --decay "4" --gamma 0.31 --img-size 224
	done
fi
