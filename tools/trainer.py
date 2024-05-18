from tqdm import tqdm
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from util.base_utils import AverageMeter, Accuracy
#  from backpack import backpack, extend
#  from backpack.extensions import BatchGrad
import numpy as np
from torch.func import functional_call, vmap, grad

from functorch.experimental import replace_all_batch_norm_modules_


def compute_per_sample_grads(model, data, targets, loss):
    batch_size = data.shape[0]
    sample_grads = [compute_grad(model, data[i], targets[i], loss) for i in range(batch_size)]
    sample_grads = zip(*sample_grads)
    sample_grads = [torch.stack(shards) for shards in sample_grads]
    return sample_grads

def compute_grad(model, sample, target, loss_fn):
    sample = sample.unsqueeze(0)  # prepend batch dimension for processing
    target = target.unsqueeze(0)

    prediction = model(sample)
    loss = loss_fn(prediction, target)

    return torch.autograd.grad(loss, list(model.parameters()))




def evaluate(config, model, criterion, test_loader):
    model.eval()
    test_loss = AverageMeter()
    test_acc = Accuracy()
    for data, target in test_loader:
        data, target = data.to(config.device), target.to(config.device)
        if config.dataset.name == 'celeba' or config.dataset.name == 'chest':
            target = target.float()
        if config.dataset.name == 'chest':
                target = target.unsqueeze(1)
        output = model(data)
        test_loss.update(criterion(output, target).item(), data.size(0))
        if config.dataset.name == 'celeba' or config.dataset.name == 'chest':
            pred = (output > 0.0).float()
            test_acc.update(pred, target)
        else:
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
        scheduler,
        ):
    train_loss = AverageMeter()
    #  replace_all_batch_norm_modules_(model)
    test_loss = AverageMeter()
    train_acc = Accuracy()
    test_acc = AverageMeter()
    np_train_acc = np.zeros(config.epochs)
    np_test_acc = np.zeros(config.epochs)
    np_eps = np.zeros(config.epochs)
    np_delta = np.zeros(config.epochs)
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}
    def compute_loss(params, buffers, sample, target):
        batch = sample.unsqueeze(0)
        targets = target.unsqueeze(0)

        predictions = functional_call(model, (params, buffers), (batch,))
        loss = criterion(predictions, targets)
        return loss
    ft_compute_grad = grad(compute_loss)
    ft_compute_sample_grad = vmap(ft_compute_grad, in_dims=(None, None, 0, 0))

    loader = iter(train_loader)
    Steps = len(train_loader)
    lot_grads = [torch.zeros_like(param).to(config.device) for param in model.parameters()]
    for epoch in range(config.epochs):
        # test_loss, test_acc = evaluate(config, model, criterion, test_loader)
        train_loss.reset()
        train_acc.reset()
        loader = iter(train_loader)
        tepoch = tqdm(range(1,Steps+1),
                desc='Epoch %d/%d' % (epoch + 1, config.epochs),
                      ) 
        model.train()
        for step in tepoch:
            data, target = next(loader)
            data, target = data.to(config.device), target.to(config.device)
            if config.dataset.name == 'celeba' or config.dataset.name == 'chest':
                target = target.float()
            if config.dataset.name == 'chest':
                target = target.unsqueeze(1)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            ft_per_sample_grads = ft_compute_sample_grad(params, buffers, data, target)
            
            sanitizer.save_grad(ft_per_sample_grads, model)
            
            
            # for grads, (name, param), lot_grad in zip(ft_per_sample_grads.values(), model.named_parameters(), lot_grads):
            #     grads  = grads.detach() + config.optimizer.weight_decay * param.data.detach().unsqueeze(0) / config.lot_size
            #     grads = clip_grad(grads)
            #     lot_grad.add_(grads)
            
            if step % (config.lot_size//config.batch_size) == 0 or step == Steps:
                sanitizer.update(model, scheduler.get_last_lr()[0])
            # sanitizer.zero_grad()
            # if step % (config.lot_size//config.batch_size) == 0 or step == Steps:
            #     for (name, param), lot_grad in zip(model.named_parameters(), lot_grads):
            #         lot_grad.div_(config.lot_size)
            #         grads = sanitizer(lot_grad)
                    
            #         param.data.sub_(scheduler.get_lr()[0] * grads)
            #         lot_grad.zero_()
            step_loss = loss.item() / data.size(0)
            
            train_loss.update(step_loss, data.size(0))
            if config.dataset.name == 'celeba' or config.dataset.name == 'chest':
                pred = (output > 0.0).float()
                # print(pred.shape)
                # print(target.shape)
                train_acc.update(pred, target)
            else:
                pred = output.argmax(dim=1, keepdim=True)
                train_acc.update(pred, target)

            tepoch.set_postfix({'train_loss': train_loss.avg, 'train_acc': train_acc.acc})

        scheduler.step()
        test_loss, test_acc = evaluate(config, model, criterion, test_loader)
        if config.optimizer.name in ['SignSGD', 'SignSGD_vote', 'P_SignSGD', 'P_SignSGD_vote']:
            print('Epoch %d/%d, Test loss: %.4f, Test acc: %.2f%%' % (epoch + 1, config.epochs, test_loss, test_acc))
            spent_eps = 0.0
            spent_delta = 0.0
            np_eps[epoch] = spent_eps
            np_delta[epoch] = spent_delta
            np_train_acc[epoch] = train_acc.acc
            np_test_acc[epoch] = test_acc
        else:
            spent_eps, _ = accountant.compute_accumulated( (epoch+1) * (len(train_loader.dataset) // config.lot_size / config.n_worker ), target_delta=config.privacy.delta)
            _, spent_delta = accountant.compute_accumulated( (epoch+1) * (len(train_loader.dataset) // config.lot_size / config.n_worker ), target_eps=config.privacy.eps)
            print('Epoch %d/%d, Test loss: %.4f, Test acc: %.2f%%, spent_eps: %.4f, spent_delta: %.4f LR: %.4f' % (epoch + 1, config.epochs, test_loss, test_acc, spent_eps, spent_delta, scheduler.get_last_lr()[0]))
            np_eps[epoch] = spent_eps
            np_delta[epoch] = spent_delta
            np_train_acc[epoch] = train_acc.acc
            np_test_acc[epoch] = test_acc
    return np_train_acc, np_test_acc, np_eps, np_delta
