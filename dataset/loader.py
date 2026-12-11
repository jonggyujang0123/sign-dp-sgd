import torch
import torchvision
import torchvision.transforms as transforms


def dataloader(config):
    if config.dataset.name == 'mnist':
        transform_train = transforms.Compose([
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.22,))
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
        # padding = 4 if config.dataset.privacy.epsilon == 0 else 0
            
        transform_train = transforms.Compose([
            transforms.RandomCrop((32, 32), padding=4) if  "ViT" not in config.model.name else transforms.RandomResizedCrop((config.dataset.img_size, config.dataset.img_size), scale=(0.2, 1.0)),
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            # transforms.RandomRotation((-10,+10)),
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            #  transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        transform_test = transforms.Compose([
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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
