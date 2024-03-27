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


# CONFIGS="
# configs/sign_dp_lo_sgd.yml
# configs/sign_dp_sgd.yml
# "

echo "==================== Brain  ===================="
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
			# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --model resnet18 --dataset brain --epochs 20 --lot-size 50 --epsilon $eps --img-size 224 --batch-size 25 --lr 0.001 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.9
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset brain --epochs 8 --model ViT-B_16 --img-size 224 --lot-size 50 --batch-size 5 --lr 0.001  --scheduler ExponentialLR --gamma 0.9 --epsilon $eps
		done
	done
fi


echo "==================== Brain ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset brain --epochs 20 --model resnet18 --img-size 224 --lot-size 50 --batch-size 25 --lr 0.001 --scheduler ExponentialLR --gamma 0.9
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset brain --epochs 20 --model resnet34 --img-size 224 --lot-size 50 --batch-size 25 --lr 0.001 --scheduler ExponentialLR --gamma 0.9
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset brain --epochs 20 --model resnet50 --img-size 224 --lot-size 50 --batch-size 25 --lr 0.001 --scheduler ExponentialLR --gamma 0.9
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset brain --epochs 8 --model ViT-B_16 --img-size 224 --lot-size 50 --batch-size 5 --lr 0.001  --scheduler ExponentialLR --gamma 0.9
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset brain --epochs 8 --model ViT-B_32 --img-size 224 --lot-size 50 --batch-size 10 --lr 0.001  --scheduler ExponentialLR --gamma 0.9
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset brain --epochs 20 --model ViT-L_16 --img-size 224 --lot-size 50 --batch-size 2 --lr 0.001  --scheduler ExponentialLR --gamma 0.9
	done
fi
