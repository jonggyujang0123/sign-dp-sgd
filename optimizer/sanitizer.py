# Description: SignSGD optimizer
import torch
import math
import numpy as np


class process_grad_batch():
    def __init__(self, norm=2, clip_val=1):
        self.norm = norm
        self.clip_val = clip_val

    def __call__(self, grad):
        if self.norm == 2:
            n = grad.shape[0]
            flat_g = grad.reshape(n, -1)
            scale = self.clip_val / torch.norm(flat_g, dim=1)
            scale[scale>1] = 1
            p_dim = len(grad.shape)
            scaling = scale.view([n] + [1]*(p_dim-1))
            grad *= scaling
            grad = torch.sum(grad, dim=0)
            return grad

        else:
            raise NotImplementedError



class SANITIZER_SIGNSGD():
    def __init__(self, config, model):
        self.lot_grads = [torch.zeros_like(param).to(config.device) for param in model.parameters()]
        self.weight_decay = config.optimizer.weight_decay
        self.lot_size = config.lot_size
        self.clip_grad = process_grad_batch( 
                norm=config.optimizer.clip_norm,
                clip_val=config.optimizer.clip_val,
                )
    def save_grad(self, ft_per_sample_grads, model):
        
        for grads, (name, param), lot_grad in zip(ft_per_sample_grads.values(), model.named_parameters(), self.lot_grads):
            grads  = grads.detach() + self.weight_decay * param.data.detach().unsqueeze(0) / self.lot_size
            grads = self.clip_grad(grads)
            lot_grad.add_(grads)

    def sanitize(self, grad):
        grad = torch.sign(grad)
        return grad

    def update(self, model, lr):
        for (name, param), lot_grad in zip(model.named_parameters(), self.lot_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = self.sanitize(lot_grad)
            param.data.sub_(lr * lot_grad)
        self.zero_grad()
    
        # for lot_grad in self.lot_grads:
        #     print(torch.norm(lot_grad))
    
    
    def zero_grad(self):
        for lot_grad in self.lot_grads:
            lot_grad.zero_()


class SANITIZER_SIGNDPSGD(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        
    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad).to(grad.device) * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad

class SANITIZER_DPSGD(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        
    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad).to(grad.device) * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        # grad = torch.sign(grad)
        return grad

class SANITIZER_SIGNDPLoSGD(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
    
    def sanitize(self, grad):
        _grad_noise = torch.rand_like(grad)
        grad_noise = torch.log(_grad_noise) - torch.log(1 - _grad_noise)
        grad_noise = grad_noise.to(grad.device) * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad
    
class SANITIZER_SIGNDPLoSGD_vote(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        self.batch_size = config.batch_size

    def sanitize(self, grad):
        _grad_noise = torch.rand_like(grad)
        grad_noise = torch.log(_grad_noise) - torch.log(1 - _grad_noise)
        grad_noise = grad_noise.to(grad.device) * self.sigma * self.clip_val / self.batch_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad

    def save_grad(self, ft_per_sample_grads, model):
        for grads, (name, param), lot_grad in zip(ft_per_sample_grads.values(), model.named_parameters(), self.lot_grads):
            grads  = grads.detach() + self.weight_decay * param.data.detach().unsqueeze(0) / self.self.batch_size
            grads = self.clip_grad(grads)
            grads = self.sanitize(grads)
            lot_grad.add_(grads)

    
    def update(self, model, lr):
        for (name, param), lot_grad in zip(model.named_parameters(), self.lot_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = torch.sign(lot_grad)
            param.data.sub_(lr * lot_grad)
        self.zero_grad()


class SANITIZER_SIGNDPSGD_vote(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        self.batch_size = config.batch_size

    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad).to(grad.device) * self.sigma * self.clip_val / self.self.batch_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad

    def save_grad(self, ft_per_sample_grads, model):
        for grads, (name, param), lot_grad in zip(ft_per_sample_grads.values(), model.named_parameters(), self.lot_grads):
            grads  = grads.detach() + self.weight_decay * param.data.detach().unsqueeze(0) / self.self.batch_size
            grads = self.clip_grad(grads)
            grads = self.sanitize(grads)
            lot_grad.add_(grads)

    
    def update(self, model, lr):
        for (name, param), lot_grad in zip(model.named_parameters(), self.lot_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = torch.sign(lot_grad)
            param.data.sub_(lr * lot_grad)
        self.zero_grad()



class SANITIZER_SIGNSGD_vote(SANITIZER_SIGNSGD):
    def __init__(self, config, model):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.batch_size = config.batch_size

    def sanitize(self, grad):
        grad = torch.sign(grad)
        return grad

    def save_grad(self, ft_per_sample_grads, model):
        for grads, (name, param), lot_grad in zip(ft_per_sample_grads.values(), model.named_parameters(), self.lot_grads):
            grads  = grads.detach() + self.weight_decay * param.data.detach().unsqueeze(0) / self.lot_size
            grads = self.clip_grad(grads)
            grads = self.sanitize(grads)
            lot_grad.add_(grads)
    
    def update(self, model, lr):
        for (name, param), lot_grad in zip(model.named_parameters(), self.lot_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = torch.sign(lot_grad)
            param.data.sub_(lr * lot_grad)
        self.zero_grad()
    
