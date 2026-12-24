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


TRAIN_PERCENT = 0.7
data = pd.read_csv("../data.csv")
data = data.drop(["sample_id", "patient_cohort", "sample_origin", "stage", "benign_sample_diagnosis", "plasma_CA19_9", "REG1A"], axis=1)
data['sex'] = data['sex'].replace({'M': 1, 'F': 0}) # encoding male=1, female=0

# one-hot encoding for multi-class classification
data['diagnosis'] = data['diagnosis'].replace({1:0, 2:1, 3:2})
data = data.sample(frac=1)

train_len = int(TRAIN_PERCENT * len(data))
train = data.iloc[:train_len, :] # 70-30 train/test split
test = data.iloc[train_len:, :]



## Hyperparameters
torch.manual_seed(0)
BATCH_SIZE = 8
LEARNING_RATE = 0.01




# create torch tensors for labels and features, and create a dataloader using these, with batching and shuffling
# also use one-hot encoding for creating the label tensors correctly
from sklearn.preprocessing import OneHotEncoder
train_labels = np.array(train['diagnosis'])
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(train_labels.reshape(-1,1))
train_labels = ohe.transform(train_labels.reshape(-1,1))
train_labels = torch.tensor(train_labels)

train_features = torch.tensor(train.drop('diagnosis',axis=1).values.astype(np.float32))
train_tensor = data_utils.TensorDataset(train_features, train_labels)
train_loader = data_utils.DataLoader(train_tensor, batch_size = BATCH_SIZE, shuffle=True)

# same process for test dataset
test_labels = np.array(test['diagnosis'])
ohe2 = OneHotEncoder(handle_unknown='ignore', sparse_output=False).fit(test_labels.reshape(-1,1))
test_labels = ohe.transform(test_labels.reshape(-1,1))
test_labels = torch.tensor(test_labels)

test_features = torch.tensor(test.drop('diagnosis',axis=1).values.astype(np.float32))
test_tensor = data_utils.TensorDataset(test_features, test_labels)
test_loader = data_utils.DataLoader(test_tensor, batch_size = BATCH_SIZE, shuffle=True)



def train_fn(model, train_loader, epochs,show_graphs=True):
    ## function for training the net using the trianloader for given number of epochs

    criterion = nn.CrossEntropyLoss() # using crossentropyloss for multiclass classification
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
            # labels = labels.unsqueeze(1)# unsqueeze to match dim of predicted, then calculate loss ## UPDATE DIM CHANGES
            loss = criterion(predicted, labels) 
            loss.backward() # calculate gradients
            optimizer.step() # update model weights


            #update metrics, log accordingly
            tot_epoch_loss += loss.item()
            num_correct = (torch.argmax(predicted,1) == torch.argmax(labels,1)).sum().item()
            epoch_correct += num_correct ## argmax to select MOST probable Class
            epoch_tot += labels.size(0)
            
        # store metrics once epoch finishes
        accuracy = epoch_correct / epoch_tot
        loss_history.append(tot_epoch_loss)
        accuracy_history.append(accuracy)

    # after training loop finishes, display graphs
    if not show_graphs:
        return
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(loss_history, label='Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss vs Epochs')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(accuracy_history, label='Training Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.title('Training Accuracy vs Epochs')
    plt.legend()

    plt.show()



def test_fn(model, test_loader,show_conf=True):
    ## function for testing our model using the testloader
    criterion = nn.CrossEntropyLoss() # same loss function
    model.eval() # switching to eval mode
    total_loss, correct_count, total = 0, 0, 0 # initialize metrics
    conf_labels, conf_preds = [], [] # lists to generate confusion matrix later on
    with torch.no_grad(): # disable gradient calculation to speed up computations- we don't need to update gradients when testing
        for i, batch in enumerate(test_loader):
            inputs, labels = batch
            # print(f"test batch {i}")
            predicted = model(inputs)
            # print("labels: ", labels)
            # print("predicted: ", predicted)
            total_loss += criterion(predicted, labels).item() # incrementing total_loss
            total += labels.size(0) # update total count of samples
            num_correct = (torch.argmax(predicted,1) == torch.argmax(labels,1)).sum().item()
            correct_count += num_correct # computes the count of correct predictions

            # updating confusion matrix lists
            conf_labels.extend(torch.argmax(labels,1).numpy())
            conf_preds.extend(torch.argmax(predicted,1).numpy())
    # print(correct_count, total)
    accuracy = correct_count / total
    if show_conf:
        conf_matrix = confusion_matrix(conf_labels, conf_preds)
        cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix = conf_matrix)
        cm_display.plot()
        plt.show()

    
    return total_loss, accuracy


def train_test(model, epochs=30,show_conf=True,show_graphs=True):
    train_fn(model, train_loader,epochs,show_graphs)
    total_loss, accuracy = test_fn(model, test_loader, show_conf)
    # print(f"Total Loss: {total_loss}")
    print(f"Accuracy: {accuracy}")
    return accuracy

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


# defining the NN class for Logistic Regression
class Multiclass(nn.Module):
    def __init__(self):
        # NN for multiclass classification
        super(Multiclass, self).__init__()
        self.hidden = nn.Linear(6, 4)
        self.act = nn.ReLU()
        self.output = nn.Linear(4, 3)
        self.softmax = nn.Softmax()
        self.initialize_weights()
    def initialize_weights(self):
        # nn.init.zeros_(self.linear.weight)
        # nn.init.zeros_(self.hidden.bias)
        # nn.init.zeros_(self.output.bias)
        pass
            

    # defining the forward pass
    def forward(self, x):
        x = self.act(self.hidden(x))
        # x = self.hidden(x)
        x = self.output(x)
        return self.softmax(x)
        # x = self.linear(x)
        # x = self.sigmoid(x)
        # return x

