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
from sklearn.preprocessing import OneHotEncoder

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("../data.csv")
data = data.drop(["sample_id", "patient_cohort", "sample_origin", "stage", "benign_sample_diagnosis", "plasma_CA19_9", "REG1A"], axis=1)
data['sex'] = data['sex'].replace({'M': 1, 'F': 0}) # encoding male=1, female=0
data['diagnosis'] = data['diagnosis'].replace({1:0, 2:1, 3:2})
data = data.sample(frac=1)

def data_to_loaders(filepath, num_clients, train_percent=0.7,BATCH_SIZE=8):
    data = pd.read_csv(filepath)
    data = data.drop(["sample_id", "patient_cohort", "sample_origin", "stage", "benign_sample_diagnosis", "plasma_CA19_9", "REG1A"], axis=1)
    data['sex'] = data['sex'].replace({'M': 1, 'F': 0}) # encoding male=1, female=0
    data['diagnosis'] = data['diagnosis'].replace({1:0, 2:1, 3:2})
    data = data.sample(frac=1)
    data['diagnosis'] = data['diagnosis'].replace({'M': 1, 'B': 0})
    print(data)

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
        train_labels = np.array(train['diagnosis'])
        ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(train_labels.reshape(-1,1))
        train_labels = ohe.transform(train_labels.reshape(-1,1))
        train_labels = torch.tensor(train_labels)
        train_features = torch.tensor(train.drop('diagnosis',axis=1).values.astype(np.float32))
        train_tensor = data_utils.TensorDataset(train_features, train_labels)
        train_loader = data_utils.DataLoader(train_tensor, batch_size = BATCH_SIZE, shuffle=True)
        train_loaders.append(train_loader)

    for test in test_list:
        test_labels = np.array(test['diagnosis'])
        ohe2 = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(test_labels.reshape(-1,1))
        test_labels = ohe.transform(test_labels.reshape(-1,1))
        test_labels = torch.tensor(test_labels)
        test_features = torch.tensor(test.drop('diagnosis',axis=1).values.astype(np.float32))
        test_tensor = data_utils.TensorDataset(test_features, test_labels)
        test_loader = data_utils.DataLoader(test_tensor, batch_size = BATCH_SIZE, shuffle=True)
        print(test_loader)
        test_loaders.append(test_loader)
    print(len(train_loaders), len(test_loaders), "LENGHTS")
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