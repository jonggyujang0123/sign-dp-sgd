from model.model import build_model
from dataset.loader import dataloader
from optimizer.build_optimizer import build_optimizer
from tools.trainer import train
import argparse
import torch.nn as nn
import yaml
from easydict import EasyDict as edict
import math

def argparser():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
    parser.add_argument('--config', default='./configs/sign_sgd.yml', type=str, help='config file')
    args = parser.parse_args()
    return args

def main():
    args = argparser()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config = edict(config)

    # Build Dataset
    train_loader, test_loader = dataloader(config)
    config.len_epoch = len(train_loader)
    # Build Model
    model = build_model(config)
    config.model_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Build Optimizer
    optimizer, sanitizer, accountant, scheduler, clip_grad = build_optimizer(
            config, 
            N_data = len(train_loader), 
            params = model.parameters()
            )
    if config.optimizer.name == 'SignDPSGD':
        print(f'The value of sigma is {accountant.sigma}')
    elif config.optimizer.name == 'SignDPLoSGD':
        print(f'The value of sigma is {accountant.sigma* math.pi / math.sqrt(3)}')
    
    # Build Criterion
    criterion = nn.CrossEntropyLoss(reduction='sum').cuda()
    # Train
    train(
        config=config,
        train_loader=train_loader,
        test_loader=test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        sanitizer=sanitizer,
        accountant=accountant,
        clip_grad=clip_grad,
        scheduler=scheduler,
        )
        

if __name__ == '__main__':
    main()
