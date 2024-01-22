# sign-dp-sgd

## 1. Installation

```bash
conda create -n dpsgdnew python=3.9
conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.7 -c pytorch -c nvidia
python setup.py develop
pip install tqdm scipy six pyyaml Easydict einops
```


## 2. Prepare model
Before downloading the models

Make dir checkpoint and go into the directory by cd checkpoint

download checkpoints from Google's official pretrained weights

Example:
```
wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz
```



