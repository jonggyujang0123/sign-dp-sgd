from torch.utils.data import Dataset
import os
import glob
import pandas as pd

import numpy as np
import torch
from PIL import Image


def process_images():
    img_list = glob.glob('./data/chest_xray/data/images_*/images/*.png')

    from tqdm import tqdm

    if not os.path.exists('./data/chest_xray/data/images'):
        os.mkdir('./data/chest_xray/data/images')

    for img_path in tqdm(img_list):
        new_path = os.path.join('./data/chest_xray/data/images/', img_path.split('/')[-1])
        if os.path.exists(new_path):
            continue
        ## Load
        img = Image.open(img_path)
        ## Resize to 224
        img = img.resize((224, 224))
        ## Save to images/
        img.save(new_path)

from tqdm import tqdm
class CXRDataset(Dataset):
    def __init__(self, root, split='train', transform=None, n_classes=8):
        self.data_dir = root
        if not os.path.exists(self.data_dir):            
            import opendatasets as od
            dataset = 'https://www.kaggle.com/datasets/nih-chest-xrays/data?rvi=1'
            od.download(dataset, data_dir='./data/chest_xray')
        if not os.path.exists(self.data_dir + '/images'):
            process_images()
            
        self.split = split
        self.transform = transform
        self.n_classes = n_classes
        
        self.list_init = self.get_list()
        # self.img_files = glob.glob(os.path.join(self.data_dir, 'images_*/images/*.png'))
        # self.list = []
        # for i in range(len(self.img_files)):
        #     if self.img_files[i].split('/')[-1] in self.list_init:
        #         self.list.append(self.img_files[i])
            
        self.labels = pd.read_csv(os.path.join(self.data_dir, 'Data_Entry_2017.csv'))
        self.labels = self.labels[self.labels["Image Index"].isin(self.list_init)]
        # self.labels['folder'] = None
        # for i in tqdm(range(len(self.labels))):
        #     for k in range(1,14):
        #         if os.path.exists(os.path.join(self.data_dir, 'images_'+str(k).zfill(3), 'images', self.labels.iloc[i]['Image Index'])):
        #             self.labels.iloc[i, self.labels.columns.get_loc('folder')] = str(k).zfill(3)
        #             # print(self.labels.iloc[i]['folder'])
        #             # print(os.path.join(self.data_dir, 'images_'+str(k).zfill(3), 'images', self.labels.iloc[i]['Image Index']))
        #             break
        #         if k==13:
        #             print('Error: Image not found')
                
        # label = np.zeros((len(self.pathology_list)), dtype=int)
        # filtered_df = self.labels[self.labels["Image Index"] == img_name]
        # for pathology in filtered_df['Finding Labels'].values[0].split('|'):
        #     if pathology in self.pathology_list:
        #         label[np.where(self.pathology_list == pathology)[0][0]] = 1
        # return label
        
        self.pathology_list = np.array(['Cardiomegaly','Emphysema','Effusion','Hernia','Nodule','Pneumothorax','Atelectasis','Pleural_Thickening','Mass','Edema','Consolidation','Infiltration','Fibrosis','Pneumonia'])
        # print(self.pathology_list)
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
        return len(self.list_init)

    def __getitem__(self, idx):
        df = self.labels.iloc[idx]
        # img_path = os.path.join(self.data_dir, f'images_{df["folder"]}/images', df['Image Index'])
        img_path = os.path.join(self.data_dir, f'images/', df['Image Index'])
        # img_path = self.list[idx]
        # img_name = img_path.split('/')[-1]
        img = Image.open(img_path).convert('RGB')
        
        # label = np.zeros((self.n_classes), dtype=int)
        if "No Finding" in df['Finding Labels']:
            label = np.zeros((1), dtype=int)
        else:
            label = np.ones((1), dtype=int)
        # for pathology in df['Finding Labels'].split('|'):
        #     ind = np.where(self.pathology_list == pathology)[0]
        #     label[ind] = 1
        if self.transform:
            img = self.transform(img)
        # print(f'image_name is {df["Image Index"]}, label is {label} ')
        return img, label
