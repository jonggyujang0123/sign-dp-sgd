# Description: SignSGD optimizer
import torch
import math
import numpy as np
class SANITIZER_SIGNSGD():
    def __init__(self):
        pass
    def __call__(self, grad):
        grad_noise = torch.zeros_like(grad).to(grad.device)
        grad += grad_noise
        grad = torch.sign(grad)
        return grad

class SANITIZER_SIGNDPSGD():
    def __init__(self, sigma, clip_val, batch_size):
        self.sigma = sigma
        self.clip_val = clip_val
        self.batch_size = batch_size
        
    def __call__(self, grad):
        grad_noise = torch.randn_like(grad).to(grad.device) * self.sigma * self.clip_val / self.batch_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad


class SANITIZER_SIGNDPLoSGD():
    def __init__(self, sigma, clip_val, batch_size):
        self.sigma = sigma
        self.clip_val = clip_val
        self.batch_size = batch_size
    
    def __call__(self, grad):
        _grad_noise = torch.rand_like(grad)
        grad_noise = torch.log(_grad_noise) - torch.log(1 - _grad_noise)
        grad_noise = grad_noise.to(grad.device) * self.sigma * self.clip_val / self.batch_size
        grad += grad_noise
        grad = torch.sign(grad)
        return grad
