# Description: SignSGD optimizer
import torch
import math
import numpy as np


class process_grad_batch():
    def __init__(self, norm=2, clip_val=1):
        self.norm = norm
        self.clip_val = clip_val

    def __call__(self, grad, norm):
        if self.norm == 2:
            n = grad.shape[0]
#            flat_g = grad.reshape(n, -1)
#            scale = self.clip_val / torch.norm(flat_g, dim=1)
            scale = self.clip_val / norm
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
        self.lot_grads = [torch.zeros_like(param).cpu() for param in model.parameters()]
        self.weight_decay = config.optimizer.weight_decay
        self.lot_size = config.lot_size
        self.clip_grad = process_grad_batch( 
                norm=config.optimizer.clip_norm,
                clip_val=config.optimizer.clip_val_per_layer,
                )
    def save_grad(self, ft_per_sample_grads, model):
        norm = None 
        # compute norm of each sample
        for grads, (name, param), lot_grad in zip(ft_per_sample_grads.values(), model.named_parameters(), self.lot_grads):
            if norm is None:
                norm = torch.zeros(grads.shape[0]).to(grads.device)
            grads_norm = torch.norm((grads.detach() + self.weight_decay * param.data.detach().unsqueeze(0) / self.lot_size).view(grads.shape[0], -1), dim=1) ** 2
            norm += grads_norm
        norm = torch.sqrt(norm)
        for grads, (name, param), lot_grad in zip(ft_per_sample_grads.values(), model.named_parameters(), self.lot_grads):
            grads  = grads.detach() + self.weight_decay * param.data.detach().unsqueeze(0) / self.lot_size
            grads = self.clip_grad(grads, norm)
            lot_grad.add_(grads.cpu())

    def sanitize(self, grad):
        grad = torch.sign(grad)
        return grad

    def update(self, model, lr):
        for (name, param), lot_grad in zip(model.named_parameters(), self.lot_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = self.sanitize(lot_grad)
            param.data.sub_(lr * lot_grad.to(param.device))
        self.zero_grad()
    
        # for lot_grad in self.lot_grads:
        #     print(torch.norm(lot_grad))
    
    
    def zero_grad(self):
        for lot_grad in self.lot_grads:
            lot_grad.zero_()



class SANITIZER_SIGNDPSGD_P(SANITIZER_SIGNSGD):
    def __init__(self, config, model):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = 3e-3
        
    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad) * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad



class SANITIZER_SIGNDPSGD(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        
    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad) * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad

class SANITIZER_DPSGD(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        
    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad) * self.sigma * self.clip_val / self.lot_size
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
        grad_noise = grad_noise * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad



class SANITIZER_SIGNSGD_vote(SANITIZER_SIGNSGD):
    def __init__(self, config, model, n_worker):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.batch_size = config.batch_size
        self.agg_grads = [torch.zeros_like(param).cpu() for param in model.parameters()]
        self.counter = 0 
        self.n_worker = n_worker
        
    def sanitize(self, grad):
        grad = torch.sign(grad)
        return grad
    
    def zero_grad_agg(self):
        for agg_grad in self.agg_grads:
            agg_grad.zero_()
            
    def update(self, model, lr):
        self.counter += 1
        
        for lot_grad, agg_grad in zip(self.lot_grads, self.agg_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = self.sanitize(lot_grad)
            agg_grad.add_(lot_grad)
        
        self.zero_grad()
        
        if self.counter % self.n_worker == 0:
            for (name, param), agg_grad in zip(model.named_parameters(), self.agg_grads):
                agg_grad = torch.sign(agg_grad)
                param.data.sub_(lr * agg_grad.to(param.device))
            self.zero_grad_agg()
        




class SANITIZER_SIGNDPLoSGD_vote(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma, n_worker):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        self.agg_grads = [torch.zeros_like(param).cpu() for param in model.parameters()]
        self.counter = 0 
        self.n_worker = n_worker
        
    def sanitize(self, grad):
        _grad_noise = torch.rand_like(grad)
        grad_noise = torch.log(_grad_noise) - torch.log(1 - _grad_noise)
        grad_noise = grad_noise * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad

    def zero_grad_agg(self):
        for agg_grad in self.agg_grads:
            agg_grad.zero_()
    
    def update(self, model, lr):
        self.counter += 1
        for lot_grad, agg_grad in zip(self.lot_grads, self.agg_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = self.sanitize(lot_grad)
            agg_grad.add_(lot_grad)
        
        self.zero_grad()
        if self.counter % self.n_worker == 0:
            for (name, param), agg_grad in zip(model.named_parameters(), self.agg_grads):
                agg_grad = torch.sign(agg_grad)
                param.data.sub_(lr * agg_grad.to(param.device))
            self.zero_grad_agg()


class SANITIZER_SIGNDPSGD_vote(SANITIZER_SIGNSGD):
    def __init__(self, config, model, sigma, n_worker):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = sigma
        self.agg_grads = [torch.zeros_like(param).cpu() for param in model.parameters()]
        self.counter = 0 
        self.n_worker = n_worker
        
    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad).to(grad.device) * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad
    
    def zero_grad_agg(self):
        for agg_grad in self.agg_grads:
            agg_grad.zero_()
    
    def update(self, model, lr):
        self.counter += 1
        for lot_grad, agg_grad in zip(self.lot_grads, self.agg_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = self.sanitize(lot_grad)
            agg_grad.add_(lot_grad)
        self.zero_grad()
        
        
        if self.counter % self.n_worker == 0:
            for (name, param), agg_grad in zip(model.named_parameters(), self.agg_grads):
                agg_grad = torch.sign(agg_grad)
                param.data.sub_(lr * agg_grad.to(param.device))
            self.zero_grad_agg()



class SANITIZER_SIGNDPSGD_P_vote(SANITIZER_SIGNSGD):
    def __init__(self, config, model, n_worker):
        super().__init__(config, model)
        self.clip_val = config.optimizer.clip_val
        self.sigma = 1e-1
        self.agg_grads = [torch.zeros_like(param).cpu() for param in model.parameters()]
        self.counter = 0 
        self.n_worker = n_worker
        
    def sanitize(self, grad):
        grad_noise = torch.randn_like(grad).to(grad.device) * self.sigma * self.clip_val / self.lot_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad
    
    def zero_grad_agg(self):
        for agg_grad in self.agg_grads:
            agg_grad.zero_()
    
    def update(self, model, lr):
        self.counter += 1
        for lot_grad, agg_grad in zip(self.lot_grads, self.agg_grads):
            lot_grad.div_(self.lot_size)
            lot_grad = self.sanitize(lot_grad)
            agg_grad.add_(lot_grad)
        self.zero_grad()
        
        
        if self.counter % self.n_worker == 0:
            for (name, param), agg_grad in zip(model.named_parameters(), self.agg_grads):
                agg_grad = torch.sign(agg_grad)
                param.data.sub_(lr * agg_grad.to(param.device))
            self.zero_grad_agg()




