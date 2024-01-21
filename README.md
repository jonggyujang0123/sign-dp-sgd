# sign-dp-sgd

## 1. Installation

```bash
conda create -n dp-sgd python=3.7
conda activate dp-sgd
pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 torchaudio===0.7.2 -f https://download.pytorch.org/whl/torch_stable.html
python setup.py develop
pip install tqdm backpack-for-pytorch scipy six pyyaml Easydict einops
conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.7 -c pytorch -c nvidia
```


## 2. Prepare model
Before downloading the models

Make dir checkpoint and go into the directory by cd checkpoint

download checkpoints from Google's official pretrained weights

Example:
```
wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz
```



