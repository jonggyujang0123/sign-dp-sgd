import torch
import torchvision
import torchvision.transforms as transforms


def dataloader(config):
    if config.dataset.name == 'mnist':
        transform_train = transforms.Compose([
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        transform_test = transform_train
        dataset_train = torchvision.datasets.MNIST(root='./data',
                                                   train=True,
                                                   download=True,
                                                   transform = transform_train)
        dataset_test = torchvision.datasets.MNIST(root='./data',
                                                  train=False,
                                                  download=True,
                                                  transform = transform_test)
    elif config.dataset.name == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop((config.dataset.img_size, config.dataset.img_size), padding=4) if config.dataset.img_size == 32 else transforms.RandomResizedCrop((config.dataset.img_size, config.dataset.img_size), scale=(0.2, 1.0)),
            #  transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            #  transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        transform_test = transforms.Compose([
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            #  transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        dataset_train = torchvision.datasets.CIFAR10(root='./data',
                                                     train=True,
                                                     download=True,
                                                     transform = transform_train)
        dataset_test = torchvision.datasets.CIFAR10(root='./data',
                                                    train=False,
                                                    download=True,
                                                    transform = transform_test)
    else:
        raise ValueError('Unknown dataset')
    train = torch.utils.data.DataLoader(dataset_train,
                                        batch_size=config.batch_size,
                                        shuffle=True,
                                        num_workers=config.num_workers)
    test = torch.utils.data.DataLoader(dataset_test,
                                       batch_size=config.batch_size,
                                       shuffle=False,
                                       num_workers=config.num_workers)
    return train, test
