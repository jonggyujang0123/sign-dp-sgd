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

echo "==================== FER-2013 ===================="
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
			CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --model resnet18 --dataset celeba --epochs 20 --lot-size 125 --epsilon $eps --img-size 128 --batch-size 25 --lr 0.001
		done
	done
fi


echo "==================== FER-2013 ===================="
echo "==================== model  =============="
echo "==============================================="

if [ "$EXP" = "all" ] || [ "$EXP" = "model" ]; then
	for config in $CONFIGS; do
		# CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 10 --model resnet18 --img-size 128 --lot-size 300 --batch-size 25 --lr 0.001 --decay "8"
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 20 --model resnet34 --img-size 128 --lot-size 125 --batch-size 25 --lr 0.001
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 20 --model resnet50 --img-size 128 --lot-size 125 --batch-size 25 --lr 0.001
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 20 --model vgg13 --img-size 128 --lot-size 125 --batch-size 25 --lr 0.0003
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 20 --model vgg13 --img-size 128 --lot-size 125 --batch-size 25 --lr 0.0003
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 20 --model vgg16 --img-size 128 --lot-size 125 --batch-size 25 --lr 0.0003
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 20 --model vgg19  --img-size 128 --lot-size 125 --batch-size 25 --lr 0.0003
		CUDA_VISIBLE_DEVICES=$GID python3 main.py --config $config --dataset celeba --epochs 5 --model ViT_B_16 --img-size 224 --lot-size 125 --batch-size 5 --decay "4" --gamma 0.31 --lr 0.001
	done
fi
