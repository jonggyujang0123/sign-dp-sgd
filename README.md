# sign-dp-sgd

Code for *Rethinking DP-SGD in Discrete Domain: Exploring Logistic Distribution in the Realm of signSGD*
(J. Jang, S. Hwang, H. J. Yang, ICML 2024, PMLR 235:21241-21265).

> **Important:** the privacy accountant of DP-signLoSGD used in the published (ICML 2024) paper is
> incorrect and underestimates ε. The corrected manuscript, with a proven accountant and re-run
> experiments, is [`corrected_manuscript/Paper.pdf`](corrected_manuscript/Paper.pdf). The default
> configuration of this repository uses the corrected accountant; the original one is kept only for
> reproduction.

## 1. Installation

```bash
conda create -n dpsgdnew python=3.9
conda activate dpsgdnew
conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.7 -c pytorch -c nvidia
python setup.py develop
pip install tqdm scipy six pyyaml Easydict einops ml-collections
pip install -U albumentations
pip install opt-einsum
```

MNIST and CIFAR-10 are downloaded automatically by `torchvision` into `./data`.

## 2. Prepare pretrained models (ViT experiments only)

```bash
mkdir pretrained_weights
wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_32.npz -P pretrained_weights/
wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz -P pretrained_weights/
wget https://storage.googleapis.com/vit_models/imagenet21k/ViT-L_16.npz -P pretrained_weights/
```

## 3. Methods

| `METHOD` | Config | Description |
|---|---|---|
| `logistic` | `configs/sign_dp_lo_sgd.yml` | DP-signLoSGD (Logistic noise) with the **corrected** accountant |
| `logistic_original` | `configs/sign_dp_lo_sgd_original.yml` | DP-signLoSGD with the **original (incorrect)** accountant of the paper — reproduction only, **not private at the stated ε** |
| `gaussian` | `configs/sign_dp_sgd.yml` | DP-signSGD (Gaussian noise) baseline |
| `all` (or empty) | all three | |

## 4. Run Scripts

```bash
# bash <script> <METHOD> <EXP> <GPU id>
bash run_script_MNIST.sh logistic all 0
bash run_script_MNIST.sh logistic_original all 0
bash run_script_MNIST.sh gaussian all 1

bash run_script_cifar10_from_scratch.sh logistic all 0      # ResNet/VGG from scratch
bash run_script_cifar10_from_scratch.sh gaussian all 1

bash run_script_cifar10.sh logistic all 0                   # fine-tuning (ResNet-ImageNet, ViT)
bash run_script_cifar10.sh gaussian all 1
```

`EXP` selects an experiment block of each script (e.g. `eps`, `model`, `batch`, `epoch`, `clip`, `delta`, or `all`).

## 5. Citation

If you use this code, please cite our paper. For the privacy accountant, please refer to the corrected
manuscript ([`corrected_manuscript/Paper.pdf`](corrected_manuscript/Paper.pdf)).

```bibtex
@InProceedings{pmlr-v235-jang24a,
  title     = {Rethinking {DP-SGD} in Discrete Domain: Exploring Logistic Distribution in the Realm of {signSGD}},
  author    = {Jang, Jonggyu and Hwang, Seongjin and Yang, Hyun Jong},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  pages     = {21241--21265},
  year      = {2024},
  volume    = {235},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v235/jang24a.html}
}
```
