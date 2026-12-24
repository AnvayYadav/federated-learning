from typing import Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torch.utils.data as data_utils
from torch import Tensor
from sklearn.metrics import confusion_matrix
from sklearn import metrics

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("../data.csv")
data = data.iloc[:, 1:]
data = data.drop("clinical_smokingstatus", axis=1)
data = data.rename(columns={"clinical_COPD": "diagnosis"})
data = data.dropna(axis=1)

def data_to_loaders(filepath, num_clients, train_percent=0.7,BATCH_SIZE=8):
    data = pd.read_csv(filepath)
    data = data.iloc[:, 1:]
    data = data.drop("clinical_smokingstatus", axis=1)
    data = data.rename(columns={"clinical_COPD": "diagnosis"})
    data = data.dropna(axis=1)

    data_list = []
    train_list, test_list = [], []
    block = int(len(data) / num_clients)
    for i in range(num_clients):
        curr_data = data.iloc[block * i: block * (i+1), :]
        data_list.append(curr_data)
        # print(curr_data)
        train_len = int(len(curr_data) * train_percent)
        curr_train = curr_data.iloc[:train_len, :]
        curr_test = curr_data.iloc[train_len:, :]
        print("Curr Train Size: ", np.shape(curr_train))
        print("Curr Test Size: ", np.shape(curr_test))
        train_list.append(curr_train)
        test_list.append(curr_test)
    
    train_loaders, test_loaders = [], []
    for train in train_list:
        train_labels = torch.tensor(train['diagnosis'].values.astype(np.float32))
        train_features = torch.tensor(train.drop('diagnosis',axis=1).values.astype(np.float32))
        tensor = data_utils.TensorDataset(train_features, train_labels)
        train_loader = data_utils.DataLoader(tensor,batch_size=BATCH_SIZE,shuffle=True)
        train_loaders.append(train_loader)
    for test in test_list:
        test_labels = torch.tensor(test['diagnosis'].values.astype(np.float32))
        test_features = torch.tensor(test.drop('diagnosis',axis=1).values.astype(np.float32))
        tensor = data_utils.TensorDataset(test_features, test_labels)
        test_loader = data_utils.DataLoader(tensor, batch_size=BATCH_SIZE,shuffle=True)
        test_loaders.append(test_loader)
    return train_loaders,test_loaders

five_client_loaders = data_to_loaders("../data.csv", 5)
# four_client_loaders = data_to_loaders("../data.csv",2)



# # for the 2 client case
# data1 = data.iloc[:284, :]
# data2 = data.iloc[284:, :]

# train1 = data1.iloc[:198, :]
# test1 = data1.iloc[198:, :]
# train2 = data2.iloc[:198, :]
# test2 = data2.iloc[198:, :]

# ## Hyperparameters
# torch.manual_seed(0)
# BATCH_SIZE = 8
# LEARNING_RATE = 0.001

# #data1
# train1_labels = torch.tensor(train1['diagnosis'].values.astype(np.float32))
# train1_features = torch.tensor(train1.drop('diagnosis',axis=1).values.astype(np.float32))
# train1_tensor = data_utils.TensorDataset(train1_features, train1_labels)
# train1_loader = data_utils.DataLoader(train1_tensor, batch_size = BATCH_SIZE,shuffle=True)

# test1_labels = torch.tensor(test1['diagnosis'].values.astype(np.float32))
# test1_features = torch.tensor(test1.drop('diagnosis',axis=1).values.astype(np.float32))
# test1_tensor = data_utils.TensorDataset(test1_features, test1_labels)
# test1_loader = data_utils.DataLoader(test1_tensor, batch_size = BATCH_SIZE, shuffle=True)



# train2_labels = torch.tensor(train2['diagnosis'].values.astype(np.float32))
# train2_features = torch.tensor(train2.drop('diagnosis',axis=1).values.astype(np.float32))
# train2_tensor = data_utils.TensorDataset(train2_features, train2_labels)
# train2_loader = data_utils.DataLoader(train2_tensor, batch_size = BATCH_SIZE,shuffle=True)

# test2_labels = torch.tensor(test2['diagnosis'].values.astype(np.float32))
# test2_features = torch.tensor(test2.drop('diagnosis',axis=1).values.astype(np.float32))
# test2_tensor = data_utils.TensorDataset(test2_features, test2_labels)
# test2_loader = data_utils.DataLoader(test2_tensor, batch_size = BATCH_SIZE, shuffle=True)