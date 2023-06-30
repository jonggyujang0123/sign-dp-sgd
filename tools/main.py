import argparse


def argparser():
    parser = argparse.ArgumentParser(description='DPSGD.')
    parser.add_argument('--dataset',
                        type=str,
                        default='mnist',
                        help='dataset name')
    parser.add_argument('--model',
                        type=str,
                        default='logistic',
                        help='model name')
    parser.add_argument('--delta',
                        type=float,
                        default=1e-5,
                        help='target delta')
    parser.add_argument('--device',
                        type=str,
                        default=('cuda' if torch.cuda.is_available() else 'cpu'),
                        help='device')
    parser.add_argument('--iterations',
                        type=int,
                        default=1000,
                        help='number of iterations')
    parser.add_argument('--lr',
                        type=float,
                        default=0.1,
                        help='learning rate')
    parser.add_argument('--microbatch-size',
                        type=int,
                        default=1,
                        help='number of microbatches')
    parser.add_argument('--mini-batch-size'
                        type=int,
                        default=256,
                        help='number of mini-batches')
    parser.add_argument('--noise-multiplier',
                        type=float,
                        default=1.3,
                        help='noise multiplier')
    parser.add_argument('--l2-norm-clip',
                        type=float,
                        default=1.5,
                        help='l2 norm clip')
    parser.add_argument('--l2-penalty',
                        type=float,
                        default=0.001,
                        help='l2 penalty')

    args = parser.parse_args()
    
    if args.dataset == 'mnist':
        args.image_size = 28
        args.num_classes = 10
        args.channels = 1
    elif args.dataset == 'cifar10':
        args.image_size = 32
        args.num_classes = 10
        args.channels = 3
    elif args.dataset == 'fashion-mnist':
        args.image_size = 28
        args.num_classes = 10
        args.channels = 1
    else:
        raise ValueError('Unknown dataset')

    return args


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
    return train, test

def train(argsm, train_dataset):
    if args.model == 'logistic':
        model = LogisticRegression(args)
    elif args.model == 'cnn':
        model = CNN(args)
    else:
        raise ValueError('Unknown model')
    
    optimizer = optim.DPSGD(
            params=model.parameters(),
            lr=args.lr,
            weight_decay=args.l2_penalty,
            microbatch_size=args.microbatch_size,
            minibatch_size=args.minibatch_size,
            noise_multiplier=args.noise_multiplier,
            l2_norm_clip=args.l2_norm_clip,
            )
    print('Achieves ({}, {}) differential privacy'.format(
        analysis.epsilon(
            len(train_dataset),
            args.microbatch_size,
            args.noise_multiplier,
            args.iterations,
            args.delta),
        args.delta))
    criterion = nn.CrossEntropyLoss()

    minibatch_loader,  microbatch_loader = sampling.get_data_loaders(
            args.minibatch_size,
            args.microbatch_size,
            args.iterations,
            )

    for 
        args.noise_multiplier, args.l2_norm_clip))

    return model


def evaluate(args, model, test_dataset):
    model.eval()
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.minibatch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss(reduction='sum')
    test_loss = 0
    correct = 0


    for data, target in test_loader:
        data, target = data.to(args.device), target.to(args.device)
        output = model(data)
        test_loss += criterion(output, target).item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        
    print('Test set: Average loss: {:.4f}, Accuracy: {:.0f}%'.format(
        test_loss, 100. * correct / len(test_loader.dataset)))

def main(args):
    train_dataset, test_dataset = dataloader(args)
    model = train(args, train_dataset)
    evaluate(args, model, test_dataset)
    

if __name__ == '__main__':
    args = argparser()
    main(args)
