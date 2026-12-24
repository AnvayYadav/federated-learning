from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch

import baseline as fb
import data as dt
import flwr as fl

NUM_ROUNDS = 10
accuracy_list = []
loss_list = []
class Client(fl.client.NumPyClient):
    def __init__(self, id, model, train_loader, test_loader, num_examples, num_rounds):
        self.model = model
        self.id = id #######
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.num_examples = num_examples
        self.num_rounds = num_rounds

    
    #function for receiving server model and setting client's local model parameters
    def set_parameters(self, parameters):
        state_dict = OrderedDict()
        keys = self.model.state_dict().keys()
        for key, param in zip(keys, parameters):
            state_dict[key] = torch.tensor(param)
        self.model.load_state_dict(state_dict,strict=True)
    
    # function for getting client's model parameters as a list of Numpy ndarrays
    def get_parameters(self, config):
        ndarray_list = []
        for val in self.model.state_dict().values():
            ndarray_list.append(val.numpy())
        # print("currently training: ", ndarray_list)
        return ndarray_list
    
    #function for 1) updating local parameters using those received from server, 2) training on local data, 
    # 3) return updated local weights to server
    def fit(self, parameters, config):
        final = False
        print("local model received global weights, will eval acc")
        if self.num_rounds == 0:
            final = True
            print("this is also the final global mdodel")
        eval_glob_acc(self.model,final=final)


        self.set_parameters(parameters)
        if self.num_rounds > 0:
            print("ROUNDS LEFT: ", self.num_rounds)
            print("local model will update weights")
            fb.train_fn(self.model,self.train_loader,epochs=30,show_graphs=False)
            self.num_rounds -= 1
        print("sent server local changes")
        return self.get_parameters(config={}), self.num_examples["trainset"], {}

    # function to update local parameters using servers' , evaluate on local test set, and return local loss + accuracy to server
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = fb.test_fn(self.model, self.test_loader,show_conf=False)
        return float(loss), self.num_examples["testset"], {"accuracy": float(accuracy)}
    
def eval_glob_acc(model,final=False):
    loss, acc = fb.test_fn(model,fb.test_loader,show_conf=final)
    loss_list.append(loss)
    accuracy_list.append(acc)

train_loader =dt.five_client_loaders[0][0]
test_loader = dt.five_client_loaders[1][0]
num_examples = {"trainset": len(train_loader), "testset": len(test_loader)}
def main():
    # pass
    # upon startup, client will initialize LogReg model and data loaders, then we start client
    model = fb.LogReg()
    # train_loader = dt.train1_loader
    # test_loader = dt.test1_loader
    # num_examples = {"trainset" : len(dt.train1_tensor), "testset" : len(dt.test2_tensor)}
    # print(num_examples)

    #starting client
    client = Client(0,model, train_loader, test_loader, num_examples, NUM_ROUNDS)
    print("CLIENT SUCCESFULLY CREATED 🥳🥳🥳")
    fl.client.start_numpy_client(server_address="0.0.0.0:8080",client=client)
    print("Global Accuracy vs. Round: ", accuracy_list)
    print("Global Loss vs. Round: ", loss_list)
    fb.plot_acc_loss(accuracy_list,loss_list, f"Round, {client_name}")


    

## simulation
def client_sim(id):
    model = fb.LogReg()
    # train_loader = dt.train1_loader
    # test_loader = dt.test1_loader
    # num_examples = {"trainset" : len(dt.train1_tensor), "testset" : len(dt.test1_tensor)}
    return Client(id, model, train_loader, test_loader, num_examples, NUM_ROUNDS)

def simulate_fed():
    strategy = fl.server.strategy.FedAvg()
    server_config = fl.server.ServerConfig(num_rounds=NUM_ROUNDS)
    glob_hist = fl.simulation.start_simulation(client_fn=client_sim,num_clients = 3,config=server_config,strategy=strategy)
    print(glob_hist.metrics_centralized)


if __name__ == "__main__":
    import sys
    client_name = sys.argv[0]
    print("Starting Up Client: ", sys.argv[0])
    main()
    # simulate_fed()
    

        