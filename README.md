# sign-dp-sgd

## 1. Installation

```bash
conda create -n dpsgdnew python=3.9
conda activate dpsgdnew
conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.7 -c pytorch -c nvidia
python setup.py develop
pip install tqdm scipy six pyyaml Easydict einops ml-collections
pip install -U albumentations
pip install torchsampler

```

- Download dataset( celeba)

```bash 
cd data
mkdir celeba
cd celeba

gdown 1I7JByq5cA3jeiEgxwtXAOOi8jwupQvCX
unzip celeba.zip
```

Chest X-ray
```bash
gdown 1ElPh9gDgDMHqFSyovOJxLJfY7PHIt43P
```



## 2. Prepare model
Before downloading the models

Make dir checkpoint and go into the directory by cd checkpoint

download checkpoints from Google's official pretrained weights

Example:
```
mkdir pretrained_weights

wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_32.npz
mv ViT-B_32.npz pretrained_weights/

wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz
mv ViT-B_16.npz pretrained_weights/

wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-L_16.npz
mv ViT-L_16.npz pretrained_weights/



```

Download kaggle dataset at https://www.kaggle.com/datasets/msambare/fer2013/code?datasetId=786787&sortBy=voteCount
```bash
cd data
unzip archive.zip
mkdir fer2013
mv train fer2013/
mv test fer2013/
```

