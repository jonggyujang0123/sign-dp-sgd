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
    parser.add_argument('--seed',
                        type=int,
                        default=1,
                        help='random seed')
    parser.add_argument('--batch-size',
                        type=int,
                        default=64,
                        help='batch size')
    parser.add_argument('--test-batch-size',
                        type=int,
                        default=1000,
                        help='test batch size')
    parser.add_argument('--epoch',
                        type=int,
                        default=200,
                        help='number of epochs')
    parser.add_argument('--lr',
                        type=float,
                        default=0.1,
                        help='learning rate')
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
    


