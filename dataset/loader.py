import torch
import torchvision
import torchvision.transforms as transforms


def dataloader(args):
    if args.dataset == 'mnist':
        train = torchvision.datasets.MNIST(root='./data', 
                                           train=True, 
                                           download=True, 
                                           transform=transforms.Compose([
                                               transforms.ToTensor(),
                                               transforms.Normalize((0.5,), (0.5,))
                                             ])
                                           )
        test = torchvision.datasets.MNIST(root='./data',
                                          train=False,
                                          download=True,
                                          transform=transforms.Compose([
                                              transforms.ToTensor(),
                                              transforms.Normalize((0.5,), (0.5,))
                                            ])
                                          )
    elif args.dataset == 'cifar10':
        train = torchvision.datasets.CIFAR10(root='./data',
                                             train=True,
                                             download=True,
                                             transform=transforms.Compose([
                                                 transforms.ToTensor(),
                                                 transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
                                                  ])
                                                )
        test = torchvision.datasets.CIFAR10(root='./data',
                                            train=False,
                                            download=True,
                                            transform=transforms.Compose([
                                                transforms.ToTensor(),
                                                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
                                                ])
                                            )
    elif args.dataset == 'fashion-mnist':
        train = torchvision.datasets.FashionMNIST(root='./data',
                                                  train=True,
                                                  download=True,
                                                  transform=transforms.Compose([
                                                      transforms.ToTensor(),
                                                      transforms.Normalize((0.5,), (0.5,))
                                                      ])
                                                  )
        test = torchvision.datasets.FashionMNIST(root='./data',
                                                 train=False,
                                                 download=True,
                                                 transform=transforms.Compose([
                                                     transforms.ToTensor(),
                                                     transforms.Normalize((0.5,), (0.5,))
                                                     ])
                                                 ) 
    else:
        raise ValueError('Unknown dataset')
    train = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=True)
    test = torch.utils.data.DataLoader(test, batch_size=args.test_batch_size, shuffle=False)
    return train, test
