import argparse
from model.model import Dense, CNN
from pyvacy.optimizer import DPSGD
from tqdm import tqdm
from dataset.loader import dataloader
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from util.base_utils import AverageMeter, Accuracy



def argparser():
    parser = argparse.ArgumentParser(description='DPSGD.')
    parser.add_argument('--dataset',
                        type=str,
                        default='mnist',
                        help='dataset name')
    parser.add_argument('--model',
                        type=str,
                        default='logistic',
                        help='model name')
    parser.add_argument('--delta',
                        type=float,
                        default=1e-5,
                        help='target delta')
    parser.add_argument('--device',
                        type=str,
                        default=('cuda' if torch.cuda.is_available() else 'cpu'),
                        help='device')
    parser.add_argument('--seed',
                        type=int,
                        default=1,
                        help='random seed')
    parser.add_argument('--batch-size',
                        type=int,
                        default=64,
                        help='batch size')
    parser.add_argument('--test-batch-size',
                        type=int,
                        default=1000,
                        help='test batch size')
    parser.add_argument('--epoch',
                        type=int,
                        default=200,
                        help='number of epochs')
    parser.add_argument('--lr',
                        type=float,
                        default=0.1,
                        help='learning rate')
    parser.add_argument('--noise-multiplier',
                        type=float,
                        default=1.3,
                        help='noise multiplier')
    parser.add_argument('--l2-norm-clip',
                        type=float,
                        default=1.5,
                        help='l2 norm clip')
    parser.add_argument('--l2-penalty',
                        type=float,
                        default=0.001,
                        help='l2 penalty')

    args = parser.parse_args()
    
    if args.dataset == 'mnist':
        args.image_size = 28
        args.num_classes = 10
        args.channels = 1
    elif args.dataset == 'cifar10':
        args.image_size = 32
        args.num_classes = 10
        args.channels = 3
    elif args.dataset == 'fashion-mnist':
        args.image_size = 28
        args.num_classes = 10
        args.channels = 1
    else:
        raise ValueError('Unknown dataset')

    return args




def evaluate(args, model, test_dataset):
    model.eval()
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.minibatch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss(reduction='sum')
    test_loss = 0
    correct = 0


    for data, target in test_loader:
        data, target = data.to(args.device), target.to(args.device)
        output = model(data)
        test_loss += criterion(output, target).item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        
    print('Test set: Average loss: {:.4f}, Accuracy: {:.0f}%'.format(
        test_loss, 100. * correct / len(test_loader.dataset)))

def main(args):
    train_loader, test_dataset = dataloader(args)
    accuracy = Accuracy()

    if args.model == 'logistic':
        model = Dense(
                in_features = args.image_size * args.image_size * args.channels,
                out_features = args.num_classes,
                ).to(args.device)
    elif args.model == 'cnn':
        model = CNN(args)
    else:
        raise ValueError('Unknown model')

    optimizer = DPSGD(
            l2_norm_clip = args.l2_norm_clip,
            noise_multiplier = args.noise_multiplier,
            batch_size = args.batch_size,
            N_data = len(train_loader),
            params= model.parameters(),
            lr=args.lr,
            weight_decay=args.l2_penalty,
            )
    criterion = nn.CrossEntropyLoss()
    
    train_loss = AverageMeter()
    train_acc = AverageMeter()
    valid_loss = AverageMeter()
    valid_acc = AverageMeter()

    start_time = time.time()

    for epoch in range(1, args.epoch + 1):
        spent_eps = optimizer.EPS_DELTA.eps
        spent_delta = optimizer.EPS_DELTA.delta
        model.train()
        tstep = tqdm(range(len(train_loader)),
                  desc='Train epoch',
                  bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(args.device), y_batch.to(args.device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.l2_norm_clip/args.batch_size)
            optimizer.step()
            train_loss.update(loss.item(), X_batch.size(0))
            train_acc.update(accuracy(model(X_batch), y_batch), X_batch.size(0))
        tepoch.set_postfix({'spent_eps': spent_eps, 'spent_delta': spent_delta, 'train_loss': train_loss.avg, 'train_acc': train_acc.avg})
        train_loss.reset()
        train_acc.reset()
        if epoch % args.eval_freq == 0:
            model.eval()
            evaluate(args, model, test_loader)

if __name__ == '__main__':
    args = argparser()
    main(args)
