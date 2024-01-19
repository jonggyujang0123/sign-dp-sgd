"""
Run main.py for different scenarios.
"""
import os
import subprocess
from datetime import datetime
from main import run_model
from easydict import EasyDict as edict
import numpy as np
import yaml
import torch

start_time = datetime.now()

configs = ['configs/sign_dp_lo_sgd.yml', 'configs/sign_dp_sgd.yml']
epsilons = [0.5, 1.0, 2.0, 4.0, 8.0]
#  models = ['resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'vgg11', 'vgg13', 'vgg16', 'vgg19', 'resnext29_8x64d', 'ResNeXt29_32x4d', 'ViT_B_16']
models = ['resnet34']


def get_config(config,
               eps=None,
               batch_size=None,
               model=None,
               ):
    with open(config_file) as f:
        config = yaml.safe_load(f)
    config = edict(config)
    config.dataset.name = 'cifar10'
    config.dataset.channels = 3
    config.privacy.delta = 1.0e-6
    config.epochs = 50
    config.scheduler.milestones = [25, 35, 45]
    if eps is not None:
        config.privacy.eps = eps
    if batch_size is not None:
        config.batch_size = batch_size
    if model is not None:
        config.model.name = model
    else:
        config.model.name = 'resnet10'
    if config.model.name == 'ViT_B_16':
        config.dataset.img_size = 224
        config.batch_size=8
    return config

def run_n_times(config):
    global n_done
    print(f'[{n_done}/{n_total}] Running {config.dataset.name}_{config.optimizer.name}_{config.model.name}_{config.privacy.eps}_{config.batch_size}')
    save_dir = os.path.join(os.getcwd(), 'results')
    train_acc = np.zeros([10, config.epochs])
    test_acc = np.zeros([10, config.epochs])
    eps = np.zeros([10, config.epochs])
    delta = np.zeros([10, config.epochs])

    for i in range(1):
        train_acc_, test_acc_, eps_, delta_ = run_model(config)
        train_acc[i, :] = train_acc_
        test_acc[i, :] = test_acc_
        eps[i, :] = eps_
        delta[i, :] = delta_

    np.save(os.path.join(save_dir, f'cifar10_{config.optimizer.name}_{config.model.name}_{config.privacy.eps}_{config.batch_size}.npy'),
            [train_acc, test_acc, eps, delta])

n_total = len(configs) * (len(epsilons) + len(models))
n_done = 0
for config_file in configs:
    #  for eps in epsilons:
    #      n_done += 1
    #      config = get_config(config_file, eps=eps)
    #      run_n_times(config)
    for model in models:
        n_done += 1
        config = get_config(config_file, model=model)
        run_n_times(config)

            #  p = subprocess.Popen(["python", os.path.join(os.getcwd(), 'main.py'), '--config', config,
            #                                    '--agent_name', str(agent), '--ue', str(ue), '--bs', str(bs), '--mu',
            #                                    str(mu), '--dir', str(save_dir)])
            # Wait for the subprocess to end. Without this, the program ends before the subprocess is finished.
            #  exit_codes = p.wait()

#  end_time = datetime.now()

