from model.model import build_model
from dataset.loader import dataloader
from optimizer.build_optimizer import build_optimizer
from tools.trainer import train
import argparse
import torch.nn as nn
import yaml
from easydict import EasyDict as edict
import math
import gc
import torch
import os
import numpy as np
def argparser():
    parser = argparse.ArgumentParser(description='Experiments')
    parser.add_argument('--config', default='./configs/sign_sgd.yml', type=str, help='config file')
    parser.add_argument('--epsilon', default=None, type=float, help='privacy budget')
    parser.add_argument('--delta', default=None, type=float, help='privacy budget')
    parser.add_argument('--model', default=None, type=str, help='model name')
    parser.add_argument('--dataset', default=None, type=str, help='dataset name')
    parser.add_argument('--batch-size', default=None, type=int, help='batch size')
    parser.add_argument('--lot-size', default=None, type=int, help='lot size')
    parser.add_argument('--img-size', default=None, type=int, help='image size')
    parser.add_argument('--lr', default=None, type=float, help='learning rate')
    parser.add_argument('--epochs', default=None, type=int, help='epochs')
    parser.add_argument('--scheduler', default=None, type=str, help='scheduler')
    parser.add_argument('--decay', default=None, type=str, help='decay')
    parser.add_argument('--gamma', default=None, type=float, help='gamma')
    parser.add_argument('--clip-grad', default=None, type=float, help='clip_grad')
    parser.add_argument('--weight-decay', default=None, type=float, help='weight_decay')
    args = parser.parse_args()
    return args

def args_to_config(args, config):
    if args.epsilon is not None:
        config.privacy.eps = args.epsilon
    if args.delta is not None:
        config.privacy.delta = args.delta
    if args.model is not None:
        config.model.name = args.model
    if args.dataset is not None:
        config.dataset.name = args.dataset
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.img_size is not None:
        config.dataset.img_size = args.img_size
    if args.lr is not None:
        config.optimizer.lr = args.lr
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.lot_size is not None:
        config.lot_size = args.lot_size
    if args.scheduler is not None:
        config.scheduler.name = args.scheduler
    if args.gamma is not None:
        config.scheduler.gamma = args.gamma
    if args.decay is not None:
        decay = [int(item) for item in args.decay.split(',')]
        config.scheduler.milestones = decay
    if args.clip_grad is not None:
        config.optimizer.clip_val = args.clip_grad
    if args.weight_decay is not None:
        config.optimizer.weight_decay = args.weight_decay
        
        
    ## Set input channel
    if config.dataset.name in ['cifar10', 'celeba', 'blood', 'brain', 'chest']:
        config.dataset.channels = 3
    else:
        config.dataset.channels = 1
    if config.dataset.name == 'fer2013':
        config.dataset.num_classes = 7
    elif config.dataset.name == 'celeba':
        config.dataset.num_classes = 40
    elif config.dataset.name == 'chest':
        config.dataset.num_classes = 1
    elif config.dataset.name in ['blood', 'brain']:
        config.dataset.num_classes = 4
    
    
    if "vote" in config.optimizer.name:
        config.n_worker = 3
        # config.lot_size = config.lot_size // config.n_worker
        # config.batch_size = config.batch_size // config.n_worker
        # assert config.lot_size >= config.batch_size
    else:
        config.n_worker = 1
    return config


def main():
    args = argparser()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config = edict(config)
    config = args_to_config(args, config)
    print(f'Running {config.dataset.name}_{config.optimizer.name}_{config.model.name}_{config.privacy.eps}_{config.lot_size}')
    # Build Dataset
    train_loader, test_loader = dataloader(config)
    config.q = config.lot_size / len(train_loader.dataset)
    if "vote" in config.optimizer.name:
        config.q = config.q 
        
    config.len_epoch = int(len(train_loader.dataset) / config.lot_size)
    # Build Model
    model = build_model(config)
    
    n_layers = len(
            [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            )
    config.optimizer.original_clip_val = config.optimizer.clip_val
    # config.optimizer.clip_val_per_layer = config.optimizer.clip_val / np.sqrt(n_layers)
    config.optimizer.clip_val_per_layer = config.optimizer.clip_val # Note: CLip by global norm, If you want to clip by layer norm, please uncomment the above line and revise sanitizer.py accordingly
    
    config.model_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Build Optimizer
    optimizer, sanitizer, accountant, scheduler = build_optimizer(
            config, 
            model = model,
            params = model.parameters()
            )
    if config.optimizer.name == 'SignDPSGD' or config.optimizer.name == 'SignDPSGD_vote':
        print(f'The value of sigma is {accountant.sigma}')
    elif config.optimizer.name == 'SignDPLoSGD' or config.optimizer.name == 'SignDPLoSGD_vote':
        print(f'The value of sigma is {accountant.sigma* math.pi / math.sqrt(3)}')
        
    # Build Criterion
    if config.dataset.name == 'celeba' or config.dataset.name == 'chest':
        criterion = torch.nn.BCEWithLogitsLoss(weight=None, size_average=None, reduce=None, reduction='sum', pos_weight=None)
        print(f'Using BCEWithLogitsLoss')
    else:
        criterion = nn.CrossEntropyLoss(reduction='sum').cuda()
    # Train
    train_acc, test_acc, eps, delta = train(
        config=config,
        train_loader=train_loader,
        test_loader=test_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        sanitizer=sanitizer,
        accountant=accountant,
        scheduler=scheduler,
        )
    np.save(os.path.join('./results/', f'{config.dataset.name}_{config.optimizer.name}_{config.model.name}_{config.epochs}_{config.privacy.eps}_{config.privacy.delta}_{config.lot_size}_{config.optimizer.clip_val}.npy'),
            [train_acc, test_acc, eps, delta])
    print(f'Saved File: {config.dataset.name}_{config.optimizer.name}_{config.model.name}_{config.epochs}_{config.privacy.eps}_{config.privacy.delta}_{config.lot_size}_{config.optimizer.clip_val}.npy')
    #  model.cpu()
    #  del model
    #  gc.collect()
    #  torch.cuda.empty_cache()
    return train_acc, test_acc, eps, delta 

if __name__ == '__main__':
    main()
