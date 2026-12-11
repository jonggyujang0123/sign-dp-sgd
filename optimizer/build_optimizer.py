import torch 
from torch.optim.lr_scheduler import StepLR, MultiStepLR, ExponentialLR, CosineAnnealingLR
from optimizer.sanitizer import SANITIZER_SIGNSGD, SANITIZER_SIGNDPSGD, SANITIZER_SIGNDPLoSGD, SANITIZER_DPSGD, SANITIZER_SIGNDPLoSGD_vote, SANITIZER_SIGNDPSGD_vote, SANITIZER_SIGNSGD_vote, SANITIZER_SIGNDPSGD_P, SANITIZER_SIGNDPSGD_P_vote
from optimizer.accountant import dpsgd_accountant
from optimizer.compute_rdp_dpsgd import compute_rdp_dpsgd
from optimizer.compute_rdp_lo_dpsgd import compute_rdp_lo_dpsgd, compute_rdp_lo_dpsgd_original

#  from optimizer.SignSGD import SignSGD
#  from pyvacy.optimizer import DPLoSignSGD
#  from pyvacy.optimizer import DPSignSGD
#  from pyvacy.optimizer import SignSGD

#  from pyvacy.rdp_accountant_DPSGD import compute_rdp, get_privacy_spent
#  from pyvacy.rdp_accountant_ import compute_rdp, get_privacy_spent




def build_optimizer(
        config,
        model,
        params,
        ):
    n_worker = config.n_worker
    # Define SGD Optimizer
    optimizer = torch.optim.SGD(
            params=params,
            lr=config.optimizer.lr,
            weight_decay=config.optimizer.weight_decay,
            momentum=config.optimizer.momentum)
    
    # Define DPSGD Sanitizer and Accountant
    if config.optimizer.name == 'SignSGD':
        sanitizer = SANITIZER_SIGNSGD(
            config=config,
            model=model
        )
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
                config = config,
                model = model,
                sigma = accountant.sigma,
                )
    elif config.optimizer.name == 'SignDPSGD_vote':
        accountant = dpsgd_accountant(
                compute_rdp = compute_rdp_dpsgd(),
                q = config.q,
                T = config.epochs * config.len_epoch,  # every worker lot is a subsampled release (was T/n_worker)
                eps = config.privacy.eps,
                delta = config.privacy.delta,
                init_sigma = config.privacy.init_sigma,
                interval = config.privacy.interval,
                iterations = config.privacy.iterations,
                )
        sanitizer = SANITIZER_SIGNDPSGD_vote(
                config = config,
                model = model,
                sigma = accountant.sigma,
                n_worker = n_worker,
                )
    elif config.optimizer.name == 'DPSGD':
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
        sanitizer = SANITIZER_DPSGD(
                config = config,
                model = model,
                sigma = accountant.sigma,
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
                config = config,
                model = model,
                sigma = accountant.sigma,
                )
    elif config.optimizer.name == 'SignDPLoSGD_original':
        # Original (incorrect) accountant of the ICML 2024 paper, Eq. (19). For reproduction only.
        accountant = dpsgd_accountant(
                compute_rdp = compute_rdp_lo_dpsgd_original(config.model_numel),
                q = config.q,
                T = config.epochs * config.len_epoch,
                eps = config.privacy.eps,
                delta = config.privacy.delta,
                init_sigma = config.privacy.init_sigma,
                interval = config.privacy.interval,
                iterations = config.privacy.iterations,
                )
        sanitizer = SANITIZER_SIGNDPLoSGD(
                config = config,
                model = model,
                sigma = accountant.sigma,
                )
    elif config.optimizer.name == 'SignDPLoSGD_vote':
        accountant = dpsgd_accountant(
                compute_rdp = compute_rdp_lo_dpsgd(config.model_numel),
                q = config.q,
                T = config.epochs * config.len_epoch,  # every worker lot is a subsampled release (was T/n_worker)
                eps = config.privacy.eps,
                delta = config.privacy.delta,
                init_sigma = config.privacy.init_sigma,
                interval = config.privacy.interval,
                iterations = config.privacy.iterations,
                )
        sanitizer = SANITIZER_SIGNDPLoSGD_vote(
                config = config,
                model = model,
                sigma = accountant.sigma,
                n_worker = n_worker,
                )
    elif config.optimizer.name == 'SignSGD_vote':
        accountant = None
        sanitizer = SANITIZER_SIGNSGD_vote(
                config = config,
                model = model,
                n_worker = n_worker,
                )
    elif config.optimizer.name == 'P_SignSGD':
        accountant = None
        sanitizer = SANITIZER_SIGNDPSGD_P(
                config = config,
                model = model,
                )
    elif config.optimizer.name == 'P_SignSGD_vote':
        accountant = None
        sanitizer = SANITIZER_SIGNDPSGD_P_vote(
                config = config,
                model = model,
                n_worker = n_worker,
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
    elif config.scheduler.name == 'CosineAnnealingLR':
        eta_min = optimizer.param_groups[0]['lr'] * 0.1
        scheduler = CosineAnnealingLR(
            optimizer = optimizer,
            T_max = config.epochs,
            eta_min= eta_min
            )
    else:
        raise NotImplementedError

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

    return optimizer, sanitizer, accountant, scheduler

if __name__ == '__main__':
    from main import argparser
    import yaml
    from easydict import EasyDict as edict
    args = argparser()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config = edict(config)
