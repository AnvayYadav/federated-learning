from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch

import baseline as fb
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
        self.set_parameters(parameters)
        # print("the global weights received were: ", self.model.state_dict())

        if self.num_rounds == 0:
            final = True
            print("this is also the final global mdodel")
        eval_glob_acc(self.model,final=final)


        
        if self.num_rounds > 0:
            print("local model will update weights")
            fb.train_fn(self.model,self.train_loader,epochs=50,show_graphs=False)
            self.num_rounds -= 1
        return self.get_parameters(config={}), self.num_examples["trainset"], {}

    # function to update local parameters using servers' , evaluate on local test set, and return local loss + accuracy to server
    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = fb.test_fn(self.model, self.test_loader,show_conf=False)
        return float(loss), self.num_examples["testset"], {"accuracy": float(accuracy)}
def eval_glob_acc(model,final=False):
    loss, acc = fb.test_fn(model,fb.test_loader,show_conf=final)
    # print("Global Loss: ", loss)
    # print("Global Acc: ", acc)
    loss_list.append(loss)
    accuracy_list.append(acc)

def main():
    # pass
    # upon startup, client will initialize LogReg model and data loaders, then we start client
    model = fb.Multiclass()
    train_loader = fb.train_loader
    test_loader = fb.test_loader
    num_examples = {"trainset" : len(fb.train_tensor), "testset" : len(fb.test_tensor)}
    # print(num_examples)

    #starting client
    client = Client(0,model, train_loader, test_loader, num_examples, NUM_ROUNDS)
    print("CLIENT SUCCESFULLY CREATED 🥳🥳🥳")
    fl.client.start_numpy_client(server_address="0.0.0.0:8080",client=client)
    print("Global Accuracy vs. Round: ", accuracy_list)
    print("Global Loss vs. Round: ", loss_list)
    fb.plot_acc_loss(accuracy_list,loss_list, "Round")


    

## simulation
def client_sim(id):
    model = fb.Multiclass()
    train_loader = fb.train_loader
    test_loader = fb.test_loader
    num_examples = {"trainset" : len(fb.train_tensor), "testset" : len(fb.test_tensor)}
    return Client(id, model, train_loader, test_loader, num_examples, NUM_ROUNDS)

def simulate_fed():
    strategy = fl.server.strategy.FedAvg()
    server_config = fl.server.ServerConfig(num_rounds=NUM_ROUNDS)
    glob_hist = fl.simulation.start_simulation(client_fn=client_sim,num_clients = 3,config=server_config,strategy=strategy)
    print(glob_hist.metrics_centralized)
    fb.plot_acc_loss(accuracy_list,loss_list, "Round")


if __name__ == "__main__":
    main()
    # simulate_fed()
    

        