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

echo "==================== chest  ===================="
echo "==================== epsilon =============="
echo "==============================================="

EPS="
1.0
2.0
4.0
8.0
"

if [ "$EXP" = "all" ] || [ "$EXP" = "eps" ]; then
	for config in $CONFIGS; do
		for eps in $EPS; do
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --model resnet18 --dataset chest --epochs 30 --lot-size 50 --epsilon $eps --img-size 224 --batch-size 50 --lr 0.001 --clip-grad 3.0 --scheduler ExponentialLR --gamma 0.8
		done
	done
fi


echo "==================== chest ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset chest --epochs 30 --model resnet18 --img-size 224 --lot-size 50 --batch-size 50 --lr 0.001 --scheduler ExponentialLR --gamma 0.8
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset chest --epochs 30 --model resnet34 --img-size 224 --lot-size 50 --batch-size 50 --lr 0.001 --scheduler ExponentialLR --gamma 0.8
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset chest --epochs 30 --model resnet50 --img-size 224 --lot-size 50 --batch-size 50 --lr 0.001 --scheduler ExponentialLR --gamma 0.8
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset chest --epochs 30 --model vgg13 --img-size 224 --lot-size 50 --batch-size 50 --lr 0.0003 --scheduler ExponentialLR --gamma 0.8
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset chest --epochs 30 --model vgg16 --img-size 224 --lot-size 50 --batch-size 50 --lr 0.0003 --scheduler ExponentialLR --gamma 0.8
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset chest --epochs 30 --model vgg19  --img-size 224 --lot-size 50 --batch-size 50 --lr 0.0003 --scheduler ExponentialLR --gamma 0.8
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset chest --epochs 5 --model ViT_B_16 --img-size 224 --lot-size 50 --batch-size 5 --lr 0.001  --scheduler ExponentialLR --gamma 0.8
	done
fi
