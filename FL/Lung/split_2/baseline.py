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


## Hyperparameters
# torch.manual_seed(0)
BATCH_SIZE = 8
LEARNING_RATE = 0.001
TRAIN_PERCENT = 0.7


train_len = int(TRAIN_PERCENT * len(data))
train = data.iloc[:train_len, :] # 70-30 train/test split
test = data.iloc[train_len:, :]


train_labels = torch.tensor(train['diagnosis'].values.astype(np.float32))
train_features = torch.tensor(train.drop('diagnosis',axis=1).values.astype(np.float32))
train_tensor = data_utils.TensorDataset(train_features, train_labels)
train_loader = data_utils.DataLoader(train_tensor, batch_size = BATCH_SIZE, shuffle=True)

test_labels = torch.tensor(test['diagnosis'].values.astype(np.float32))
test_features = torch.tensor(test.drop('diagnosis',axis=1).values.astype(np.float32))
test_tensor = data_utils.TensorDataset(test_features, test_labels)
test_loader = data_utils.DataLoader(test_tensor, batch_size = BATCH_SIZE, shuffle=True)

def train_fn(model, train_loader, epochs,show_graphs=True):
    ## function for training the net using the trianloader for given number of epochs

    criterion = nn.BCELoss() # using binary cross entropy loss since binary classification task
    # optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE) #TODO: try optimizers like ADAM as well, tweak lr
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # optimizer = 

    # lists used for plotting later on
    loss_history, accuracy_history = [], []

    # training loop
    for epoch in range(epochs):
        tot_epoch_loss, epoch_correct, epoch_tot = 0,0,0
        
        for batch_idx, batch in enumerate(train_loader):
            # training code
            inputs, labels = batch
            optimizer.zero_grad() # zero-out the gradient for each new batch
            predicted = model(inputs) # predict outputs
            labels = labels.unsqueeze(1)# unsqueeze to match dim of predicted, then calculate loss
            loss = criterion(predicted, labels) 
            loss.backward() # calculate gradients
            optimizer.step() # update model weights


            #update metrics, log accordingly
            tot_epoch_loss += loss.item()
            predicted = (predicted >= 0.5).float()
            epoch_correct += (predicted == labels).sum().item()
            epoch_tot += labels.size(0)
            
        # store metrics once epoch finishes
        accuracy = epoch_correct / epoch_tot
        loss_history.append(tot_epoch_loss)
        accuracy_history.append(accuracy)

    # after training loop finishes, display graphs
    if not show_graphs:
        return
    plot_acc_loss(accuracy_history,loss_history, 'Epoch')

def plot_acc_loss(accuracy_history,loss_history,xlabel):
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(accuracy_history, label='Training Accuracy')
    plt.xlabel(xlabel)
    plt.ylabel('Accuracy (%)')
    plt.title(f'Training Accuracy vs {xlabel}')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(loss_history, label='Training Loss')
    plt.xlabel(xlabel)
    plt.ylabel('Loss')
    plt.title(f'Training Loss vs {xlabel}')
    plt.legend()

    plt.show()

def train_fn(model, train_loader, epochs,show_graphs=True):
    ## function for training the net using the trianloader for given number of epochs

    criterion = nn.BCELoss() # using binary cross entropy loss since binary classification task
    # optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE) #TODO: try optimizers like ADAM as well, tweak lr
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # optimizer = 

    # lists used for plotting later on
    loss_history, accuracy_history = [], []

    # training loop
    for epoch in range(epochs):
        tot_epoch_loss, epoch_correct, epoch_tot = 0,0,0
        
        for batch_idx, batch in enumerate(train_loader):
            # training code
            inputs, labels = batch
            optimizer.zero_grad() # zero-out the gradient for each new batch
            predicted = model(inputs) # predict outputs
            labels = labels.unsqueeze(1)# unsqueeze to match dim of predicted, then calculate loss
            loss = criterion(predicted, labels) 
            loss.backward() # calculate gradients
            optimizer.step() # update model weights


            #update metrics, log accordingly
            tot_epoch_loss += loss.item()
            predicted = (predicted >= 0.5).float()
            epoch_correct += (predicted == labels).sum().item()
            epoch_tot += labels.size(0)
            
        # store metrics once epoch finishes
        accuracy = epoch_correct / epoch_tot
        loss_history.append(tot_epoch_loss)
        accuracy_history.append(accuracy)

    # after training loop finishes, display graphs
    if not show_graphs:
        return
    plot_acc_loss(accuracy_history,loss_history, 'Epoch')

def test_fn(model, test_loader,show_conf=True):
    ## function for testing our model using the testloader
    criterion = nn.BCELoss() # same loss function
    model.eval() # switching to eval mode
    total_loss, correct_count, total = 0, 0, 0 # initialize metrics
    conf_labels, conf_preds = [], [] # lists to generate confusion matrix later on
    with torch.no_grad(): # disable gradient calculation to speed up computations- we don't need to update gradients when testing
        for batch in test_loader:
            inputs, labels = batch
            predicted = model(inputs)
            predicted = (predicted >= 0.5).float() # since binary classification, threshold >= 0.5 to 1, else 0
            labels = labels.unsqueeze(1)
            total += labels.size(0) # update total count of samples
            correct_count += (predicted == labels).sum().item() # computes the count of correct predictions
            total_loss += criterion(predicted, labels).item() # incrementing total_loss

            # updating confusion matrix lists
            conf_labels.extend(labels.numpy())
            conf_preds.extend(predicted.numpy())
    # print(correct_count, total)
    accuracy = correct_count / total
    if show_conf:
        conf_matrix = confusion_matrix(conf_labels, conf_preds)
        cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = conf_matrix)
        cm_display.plot()
        plt.show()

    
    return total_loss, accuracy

def train_test(model, epochs=100,show_conf=True,show_graphs=True):
    train_fn(model, train_loader,epochs,show_graphs)
    total_loss, accuracy = test_fn(model, test_loader, show_conf)
    # print(f"Total Loss: {total_loss}")
    print(f"Accuracy: {accuracy}")
    return accuracy


class LogReg(nn.Module):
    def __init__(self):
        # NN for logistic regression: 1 input layer + sigmoid activation
        super(LogReg, self).__init__()
        self.linear = nn.Linear(989,1)
        self.sigmoid = nn.Sigmoid()
        self.initialize_weights()
    def initialize_weights(self):
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
            

    # defining the forward pass
    def forward(self, x):
        x = self.linear(x)
        x = self.sigmoid(x)
        return x
    
def main():
    print("exp 1: logistic regression")
    train_test(LogReg(),epochs=100)
    


if __name__ == "__main__":
    main()
