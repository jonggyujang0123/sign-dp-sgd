from torch.utils.data import Dataset
import os
import glob
import pandas as pd

import numpy as np
import torch
from PIL import Image

class CXRDataset(Dataset):
    def __init__(self, root, split='train', transform=None, n_classes=8):
        self.data_dir = root
        self.split = split
        self.transform = transform
        self.n_classes = n_classes
        
        self.list_init = self.get_list()
        self.img_files = glob.glob(os.path.join(self.data_dir, 'images_*/images/*.png'))
        self.list = []
        for i in range(len(self.img_files)):
            if self.img_files[i].split('/')[-1] in self.list_init:
                self.list.append(self.img_files[i])
            
        self.labels = pd.read_csv(os.path.join(self.data_dir, 'Data_Entry_2017.csv'))
        
        if n_classes == 14:
            self.pathology_list = np.array(['Cardiomegaly','Emphysema','Effusion','Hernia','Nodule','Pneumothorax','Atelectasis','Pleural_Thickening','Mass','Edema','Consolidation','Infiltration','Fibrosis','Pneumonia'])
        elif n_classes == 8:
            self.pathology_list = np.array(['Cardiomegaly','Effusion','Nodule','Pneumothorax','Atelectasis','Mass','Pneumonia', 'Infiltration'])
        else:
            raise ValueError('Invalid number of classes')
        
    def get_list(self):
        if self.split == 'train':
            f = open(os.path.join(self.data_dir, 'train_val_list.txt'), 'r')
            train_list = str.split(f.read(), '\n')
            return train_list
        else:
            f = open(os.path.join(self.data_dir, 'test_list.txt'), 'r')
            test_list = str.split(f.read(), '\n')
            return test_list

    def __len__(self):
        return len(self.list)

    def get_label(self, img_name):
        label = np.zeros((len(self.pathology_list)), dtype=int)
        filtered_df = self.labels[self.labels["Image Index"] == img_name]
        for pathology in filtered_df['Finding Labels'].values[0].split('|'):
            if pathology in self.pathology_list:
                label[np.where(self.pathology_list == pathology)[0][0]] = 1
        return label

    def __getitem__(self, idx):
        img_path = self.list[idx]
        img_name = img_path.split('/')[-1]
        img = Image.open(img_path).convert('RGB')
        label = self.get_label(img_name)
        if self.transform:
            img = self.transform(img)
        return img, label