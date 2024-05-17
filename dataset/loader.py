import torch
import torchvision
import torchvision.transforms as transforms
import os

import numpy as np  
import torchvision.transforms.functional as F
from torchsampler import ImbalancedDatasetSampler

class SquarePad:
	def __call__(self, image):
		w, h = image.size
		max_wh = np.max([w, h])
		hp = int((max_wh - w) / 2)
		vp = int((max_wh - h) / 2)
		padding = (hp, vp, hp, vp)
		return F.pad(image, padding, 0, 'constant')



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
    elif config.dataset.name == 'chest':
        root_dir = './data/chest_xray'
        if not os.path.exists(root_dir):
            import opendatasets as od
            dataset = 'https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia'
            od.download(dataset, data_dir=root_dir)
        
        transform_train = transforms.Compose([
            transforms.RandomResizedCrop((config.dataset.img_size, config.dataset.img_size), scale=(0.7, 1)),
#            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.RandomRotation((-10,+10)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Grayscale(num_output_channels=3),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
        ])
        transform_test = transforms.Compose([
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Grayscale(num_output_channels=3),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
        ])
        dataset_train = torchvision.datasets.ImageFolder(root=root_dir+'/chest-xray-pneumonia/chest_xray/train',
                                                         transform=transform_train)
        dataset_test = torchvision.datasets.ImageFolder(root=root_dir+'/chest-xray-pneumonia/chest_xray/test',
                                                        transform=transform_test)
                                                        
    elif config.dataset.name == 'celeba':
        transform_train = transforms.Compose([
            transforms.CenterCrop((160, 160)),
            transforms.RandomResizedCrop((config.dataset.img_size, config.dataset.img_size), scale=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.CenterCrop((160, 160)),
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            #  transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        dataset_train = torchvision.datasets.CelebA(root='./data',
                                                         transform=transform_train,
                                                         download=True,
                                                         split='train'
                                                         )
        dataset_train = torch.utils.data.Subset(dataset_train, range(0, 60000))
        dataset_test = torchvision.datasets.CelebA(root='./data',
                                                        split='test',
                                                        download=True,
                                                        transform=transform_test)
    elif config.dataset.name == 'blood':
        root_dir = './data/blood_cell'
        if not os.path.exists(root_dir):
            import opendatasets as od
            dataset = 'https://www.kaggle.com/paultimothymooney/blood-cells'
            od.download(dataset, data_dir=root_dir)
        transform_train = transforms.Compose([
            # SquarePad(),
            # transforms.RandomRotation((-30,+30)) if "ViT" in config.model.name else transforms.RandomRotation((0)),
            transforms.RandomResizedCrop((config.dataset.img_size, config.dataset.img_size), scale=(0.2, 1.0)) if "ViT" in config.model.name else transforms.RandomResizedCrop((config.dataset.img_size, config.dataset.img_size), scale=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            # SquarePad(),
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        dataset_train = torchvision.datasets.ImageFolder(root=root_dir+'/blood-cells/dataset2-master/dataset2-master/images/TRAIN',
                                                         transform=transform_train)
        dataset_test = torchvision.datasets.ImageFolder(root=root_dir+'/blood-cells/dataset2-master/dataset2-master/images/TEST',
                                                        transform=transform_test)
    
    elif config.dataset.name == 'brain':
        root_dir = './data/brain_tumor'
        if not os.path.exists(root_dir):
            import opendatasets as od
            dataset = 'https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset'
            od.download(dataset, data_dir=root_dir)
        transform_train = transforms.Compose([
            transforms.RandomResizedCrop((config.dataset.img_size, config.dataset.img_size), scale=(0.95, 1.0)),
            transforms.RandomRotation((-5,+5)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.Resize((config.dataset.img_size, config.dataset.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        dataset_train = torchvision.datasets.ImageFolder(root=root_dir+'/brain-tumor-mri-dataset/Training',
                                                         transform=transform_train)
        dataset_test = torchvision.datasets.ImageFolder(root=root_dir+'/brain-tumor-mri-dataset/Testing',
                                                        transform=transform_test)
        
    else:
        raise ValueError('Unknown dataset')
    
    if config.dataset.name == 'chest':
        train = torch.utils.data.DataLoader(dataset_train,
                                            batch_size=config.batch_size,
                                            shuffle=False,
                                            sampler = ImbalancedDatasetSampler(dataset_train),
                                            num_workers=config.num_workers)    
    else:
        train = torch.utils.data.DataLoader(dataset_train,
                                            batch_size=config.batch_size,
                                            shuffle=True,
                                            num_workers=config.num_workers)
    test = torch.utils.data.DataLoader(dataset_test,
                                    batch_size=config.batch_size,
                                    shuffle=False,
                                    num_workers=config.num_workers)
    return train, test
