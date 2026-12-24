from typing import Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import torch.utils.data as data_utils
from torch import Tensor

import pandas as pd
data = pd.read_csv("data.csv")
data = data.iloc[:, 1:32]
data['diagnosis'] = data['diagnosis'].replace({'M': 1, 'B': 0})
train = data.iloc[:400, :]
test = data.iloc[400:, :]

train_labels = torch.tensor(train['diagnosis'].values.astype(np.float32))
train_features = torch.tensor(train.drop('diagnosis',axis=1).values.astype(np.float32))
train_tensor = data_utils.TensorDataset(train_features, train_labels)
trainloader = data_utils.DataLoader(train_tensor, batch_size = 32, shuffle=True)


test_labels = torch.tensor(test['diagnosis'].values.astype(np.float32))
test_features = torch.tensor(test.drop('diagnosis',axis=1).values.astype(np.float32))
test_tensor = data_sutils.TensorDataset(test_features, test_labels)
testloader = data_utils.DataLoader(test_tensor, batch_size = 32, shuffle=True)

def load_data():
    return trainloader, testloader, {"trainset" : len(train_tensor), "testset" : len(test_tensor)}

class Net(nn.Module):

    def __init__(self):
        super(Net, self).__init__()
        self.linear = nn.Linear(30,1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.linear(x)
        x = self.sigmoid(x)
        return x

def train_fn(net,trainloader,epochs, device):
    """Train the network."""
    # Define loss and optimizer
    criterion = nn.BCELoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001)

    print(f"Training {epochs} epoch(s) w/ {len(trainloader)} batches each")

    # Train the network
    for epoch in range(epochs):
        for inputs, labels in trainloader:
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels.unsqueeze(1))  # Assuming labels are 0 or 1
            loss.backward()
            optimizer.step()
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

def test_fn(net, testloader):
    criterion = nn.BCELoss()
    net.eval()
    correct = 0
    total = 0
    loss = 0.0
    with torch.no_grad():
        for inputs, labels in testloader:
            outputs = net(inputs)
            predicted = (outputs >= 0.5).float()  # Assuming threshold of 0.5 for binary classification

            labels = labels.unsqueeze(1).float() 
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            loss += criterion(outputs, labels).item()
    accuracy = correct / total
    return loss, accuracy

def main():
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Centralized PyTorch training")
    print("Load data")
    trainloader, testloader, _ = load_data()
    print("Start training")
    net=Net().to(DEVICE)
    train_fn(net=net, trainloader=trainloader, epochs=20, device=DEVICE)
    print("Evaluate model")
    loss, accuracy = test_fn(net=net, testloader=testloader)
    print("Loss: ", loss)
    print("Accuracy: ", accuracy)

if __name__ == "__main__":
    main()