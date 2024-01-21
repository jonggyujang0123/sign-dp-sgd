import torch 
from torch.optim.lr_scheduler import StepLR, MultiStepLR, ExponentialLR
from optimizer.sanitizer import SANITIZER_SIGNSGD, SANITIZER_SIGNDPSGD, SANITIZER_SIGNDPLoSGD
from optimizer.accountant import dpsgd_accountant
from optimizer.compute_rdp_dpsgd import compute_rdp_dpsgd
from optimizer.compute_rdp_lo_dpsgd import compute_rdp_lo_dpsgd

#  from optimizer.SignSGD import SignSGD
#  from pyvacy.optimizer import DPLoSignSGD
#  from pyvacy.optimizer import DPSignSGD
#  from pyvacy.optimizer import SignSGD

#  from pyvacy.rdp_accountant_DPSGD import compute_rdp, get_privacy_spent
#  from pyvacy.rdp_accountant_ import compute_rdp, get_privacy_spent


class process_grad_batch():
    def __init__(self, norm=2, clip_val=1):
        self.norm = norm
        self.clip_val = clip_val

    def __call__(self, grad):
        if self.norm == 2:
            #  for p in params:
                #  n = p.shape[0]
            #  grad_norm_list = torch.zeros(n).cuda()
            #  for p in params:
            #      if hasattr(p, 'grad_batch'):
            #          flat_g = p.grad_batch.reshape(n, -1)
            #          current_norm_list = torch.norm(flat_g, dim=1)
            #          grad_norm_list += torch.square(current_norm_list)
            #  grad_norm_list = torch.sqrt(grad_norm_list)
            #  scaling = self.clip_val/grad_norm_list
            #  scaling[scaling>1] = 1
            #  param_updated = list()
            #  for p in params:
            n = grad.shape[0]
            flat_g = grad.reshape(n, -1)
            scale = self.clip_val / torch.norm(flat_g, dim=1)
            scale[scale>1] = 1
            p_dim = len(grad.shape)
            scaling = scale.view([n] + [1]*(p_dim-1))
            grad *= scaling
            grad = torch.sum(grad, dim=0)
            return grad
                #  flat_g = p.reshape(n, -1)
                #  scale = self.clip_val / torch.norm(flat_g, dim=1)
                #  scale[scale>1] = 1
                #  p_dim = len(p.shape)
                #  scaling = scale.view([n] + [1]*(p_dim-1))
                #  p *= scaling
                #  p = torch.mean(p, dim=0)
                #  param_updated.append(p)

        elif self.norm == 'infty':

            for p in params:
                if hasattr(p, 'grad_batch'):
                    scale = self.clip_val / p.grad_batch.abs()
                    scale[scale>1] = 1
                    p.grad_batch *= scale
                    p.grad = torch.mean(p.grad_batch, dim=0)
                    p.grad_batch.mul_(0.)
        else:
            raise NotImplementedError
        return param_updated


def build_optimizer(
        config,
        N_data,
        params,
        ):

    # Define SGD Optimizer
    optimizer = torch.optim.SGD(
            params=params,
            lr=config.optimizer.lr,
            weight_decay=config.optimizer.weight_decay,
            momentum=config.optimizer.momentum)
    
    # Define DPSGD Sanitizer and Accountant
    if config.optimizer.name == 'SignSGD':
        sanitizer = SANITIZER_SIGNSGD()
        accountant = None   
    elif config.optimizer.name == 'SignDPSGD':
        accountant = dpsgd_accountant(
                compute_rdp = compute_rdp_dpsgd(),
                q = config.q,
                T = config.epochs * config.len_epoch,
                eps = config.privacy.eps,
                delta = config.privacy.delta,
                init_sigma = config.privacy.init_sigma,
                interval = config.privacy.interval,
                iterations = config.privacy.iterations,
                )
        sanitizer = SANITIZER_SIGNDPSGD(
                sigma = accountant.sigma,
                clip_val = config.optimizer.clip_val,
                lot_size = config.lot_size,
                )
    elif config.optimizer.name == 'SignDPLoSGD':
        accountant = dpsgd_accountant(
                compute_rdp = compute_rdp_lo_dpsgd(config.model_numel),
                q = config.q,
                T = config.epochs * config.len_epoch,
                eps = config.privacy.eps,
                delta = config.privacy.delta,
                init_sigma = config.privacy.init_sigma,
                interval = config.privacy.interval,
                iterations = config.privacy.iterations,
                )
        sanitizer = SANITIZER_SIGNDPLoSGD(
                sigma = accountant.sigma,
                clip_val = config.optimizer.clip_val,
                lot_size = config.lot_size,
                )
    else:
        raise NotImplementedError
    if config.scheduler.name == 'StepLR':
        scheduler = StepLR(
            optimizer=optimizer,
            step_size=config.scheduler.step_size,
            gamma=config.scheduler.gamma,
        )
    elif config.scheduler.name == 'MultiStepLR':
        scheduler = MultiStepLR(
            optimizer=optimizer,
            milestones=config.scheduler.milestones,
            gamma=config.scheduler.gamma,
        )
    elif config.scheduler.name == 'ExponentialLR':
        scheduler = ExponentialLR(
            optimizer=optimizer,
            gamma=config.scheduler.gamma,
        )
    else:
        raise NotImplementedError
    clip_grad = process_grad_batch( 
            norm=config.optimizer.clip_norm,
            clip_val=config.optimizer.clip_val,
            )
    #  if args.optimizer == 'DPSGD':
    #      optimizer = DPSGD(
    #          l2_norm_clip=args.l2_norm_clip,
    #          noise_multiplier=args.noise_multiplier,
    #          batch_size=args.batch_size,
    #          N_data=args.N_data,
    #          params=args.params,
    #          lr=args.lr,
    #          weight_decay=args.l2_penalty,
    #      )

    return optimizer, sanitizer, accountant, scheduler, clip_grad

if __name__ == '__main__':
    from main import argparser
    import yaml
    from easydict import EasyDict as edict
    args = argparser()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config = edict(config)
