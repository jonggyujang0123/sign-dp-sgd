# /bin/bash

METHOD="$1"
EXP="$2"
# METHOD: logistic | logistic_original | gaussian | all
# EXP: see the experiment blocks below 
GID="$3"

if [ "$METHOD" = "logistic" ]; then
	CONFIGS="configs/sign_dp_lo_sgd.yml"           # DP-signLoSGD, corrected accountant
elif [ "$METHOD" = "logistic_original" ]; then
	CONFIGS="configs/sign_dp_lo_sgd_original.yml"  # DP-signLoSGD, original (incorrect) accountant of the paper
elif [ "$METHOD" = "gaussian" ]; then
	CONFIGS="configs/sign_dp_sgd.yml"              # DP-signSGD (Gaussian) baseline
else
	CONFIGS="
	configs/sign_dp_lo_sgd.yml
	configs/sign_dp_lo_sgd_original.yml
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
12.8
"

if [ "$EXP" = "all" ] || [ "$EXP" = "eps" ]; then
	for config in $CONFIGS; do
		for eps in $EPS; do
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet18 --batch-size 25 --lot-size 125 --epochs 20 --lr 0.001 --clip-grad 3.0 --epsilon $eps --img-size 128
		done
	done
fi


echo "==================== cifar10 ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet18 --batch-size 25 --lot-size 125 --epochs 20 --lr 0.001 --clip-grad 4.0 --img-size 128
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet34 --batch-size 25 --lot-size 125 --epochs 20 --lr 0.001 --clip-grad 4.0 --img-size 128
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --model resnet50 --batch-size 25 --lot-size 125 --epochs 20 --lr 0.001 --clip-grad 4.0 --img-size 128
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 5 --model ViT-B_16 --batch-size 9 --lot-size 45 --epochs 5 --lr 0.001 --clip-grad 3.0 --img-size 224 --decay "4" --gamma 0.31
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset cifar10 --epochs 5 --model ViT-B_32 --batch-size 9 --lot-size 45 --epochs 5 --lr 0.001 --clip-grad 3.0 --img-size 224 --decay "4" --gamma 0.31
	done
fi
