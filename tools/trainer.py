from tqdm import tqdm
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from util.base_utils import AverageMeter, Accuracy
from backpack import backpack, extend
from backpack.extensions import BatchGrad
import numpy as np
def evaluate(config, model, criterion, test_loader):
    model.eval()
    test_loss = AverageMeter()
    test_acc = Accuracy()
    for data, target in test_loader:
        data, target = data.to(config.device), target.to(config.device)
        output = model(data)
        test_loss.update(criterion(output, target).item(), data.size(0))
        pred = output.argmax(dim=1, keepdim=True)
        test_acc.update(pred, target)
    return test_loss.avg, test_acc.acc

def train(
        config,
        train_loader,
        test_loader,
        model,
        criterion,
        optimizer,
        sanitizer,
        accountant,
        clip_grad,
        scheduler,
        ):
    model = extend(model)
    train_loss = AverageMeter()
    test_loss = AverageMeter()
    train_acc = Accuracy()
    test_acc = AverageMeter()
    np_train_acc = np.zeros(config.epochs)
    np_test_acc = np.zeros(config.epochs)
    np_eps = np.zeros(config.epochs)
    np_delta = np.zeros(config.epochs)

    loader = iter(train_loader)
    Steps = len(train_loader)
    for epoch in range(config.epochs):
        train_loss.reset()
        train_acc.reset()
        loader = iter(train_loader)
        tepoch = tqdm(range(Steps),
                desc='Epoch %d/%d' % (epoch + 1, config.epochs),
                      ) 
        model.train()
        for step in tepoch:
            data, target = next(loader)
            data, target = data.to(config.device), target.to(config.device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            with backpack(BatchGrad()):
                loss.backward()
                clip_grad(list(model.parameters()))
                for p in model.parameters(): 
                    p.grad.data = sanitizer(p.grad.data)
            optimizer.step()
            step_loss = loss.item() / data.size(0)
            
            train_loss.update(step_loss, data.size(0))
            pred = output.argmax(dim=1, keepdim=True)
            train_acc.update(pred, target)

            tepoch.set_postfix({'train_loss': train_loss.avg, 'train_acc': train_acc.acc})

        scheduler.step()
        test_loss, test_acc = evaluate(config, model, criterion, test_loader)
        if config.privacy:
            spent_eps, _ = accountant.compute_accumulated( (epoch+1) * Steps, target_delta=config.privacy.delta)
            _, spent_delta = accountant.compute_accumulated( (epoch+1) * Steps, target_eps=config.privacy.eps)
            print('Epoch %d/%d, Test loss: %.4f, Test acc: %.2f%%, spent_eps: %.4f, spent_delta: %.4f LR: %.4f' % (epoch + 1, config.epochs, test_loss, test_acc, spent_eps, spent_delta, scheduler.get_lr()[0]))
            np_eps[epoch] = spent_eps
            np_delta[epoch] = spent_delta
            np_train_acc[epoch] = train_acc.acc
            np_test_acc[epoch] = test_acc
        else:
            print('Epoch %d/%d, Test loss: %.4f, Test acc: %.2f%%' % (epoch + 1, config.epochs, test_loss, test_acc))
    return np_train_acc, np_test_acc, np_eps, np_delta
