import numpy as np
from glob import glob

from argparse import ArgumentParser

parser = ArgumentParser()
parser.add_argument('method', type=str, default='logistic')
parser.add_argument('dataset', type=str, default='blood')
args = parser.parse_args()

dataset = args.dataset
method = args.method

if method == 'logistic':
    method = 'SignDPLoSGD'
elif method == 'logistic_vote':
    method = 'SignDPLoSGD_vote'
elif method == 'gaussian':
    method = 'SignDPSGD'
elif method == 'gaussian_vote':
    method = 'SignDPSGD_vote'
elif method == 'sgd':
    method = 'SignSGD'
elif method == 'sgd_vote':
    method = 'SignSGD_vote'
elif method == 'sgd_p':
    method = 'P_SignSGD'
elif method == 'sgd_p_vote':
    method = 'P_SignSGD_vote'


def load_data():
    # dir = f'./results/{dataset}_{method}_{model}_{eps}*.npy'
    dir = f'./results/{dataset}_{method}*.npy'
    files = glob(dir)
    files.sort()
    for file in files:
        # print(file)
        data = np.load(file)
        print(f"{file}'s training acc: {np.max(data[0])}, testing acc: {np.max(data[1])}")


load_data()
