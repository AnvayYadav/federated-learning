import flwr as fl
import torch
# from flwr.server.server import Server
from flwr.server.history import History
from flwr.common.logger import log
from flwr.server.strategy import FedAvgAndroid
import baseline as fb
import timeit
from logging import DEBUG, INFO
from baseline import LogReg
from myserver import MyServer
from collections import OrderedDict

NUM_ROUNDS = 3

# param_to_ndarr = FedAvgAndroid().parameters_to_ndarrays
# strategy = fl.server.strategy.FedAvg()

server_config = fl.server.ServerConfig(num_rounds=NUM_ROUNDS + 1)
# client_manager = fl.server.client_manager.SimpleClientManager()


# class MyServer(Server):
#     def __init__(self, client_manager):
#         super().__init__(client_manager=client_manager)
    
#     def fit(self, num_rounds, timeout):
#         """Run federated averaging for a number of rounds."""
#         history = History()

#         # Initialize parameters
#         log(INFO, "Initializing global parameters")
#         self.parameters = self._get_initial_parameters(timeout=timeout)
#         log(INFO, "Evaluating initial parameters", self.parameters)
#         res = self.strategy.evaluate(0, parameters=self.parameters)
#         print("INITIAL PARAMETER EVALUATION, ", res)
#         if res is not None:
#             log(INFO,"initial parameters (loss, other metrics): %s, %s",res[0],res[1])
#             history.add_loss_centralized(server_round=0, loss=res[0])
#             history.add_metrics_centralized(server_round=0, metrics=res[1])

#         # Run federated learning for num_rounds
#         log(INFO, "FL starting")
#         start_time = timeit.default_timer()

#         for current_round in range(1, num_rounds + 1):
#             # Train model and replace previous global model
#             res_fit = self.fit_round(
#                 server_round=current_round,
#                 timeout=timeout,
#             )
#             if res_fit is not None:
#                 parameters_prime, fit_metrics, _ = res_fit  # fit_metrics_aggregated
#                 if parameters_prime:
#                     self.parameters = parameters_prime
#                 history.add_metrics_distributed_fit(
#                     server_round=current_round, metrics=fit_metrics
#                 )

#             # Evaluate model using strategy implementation
#             res_cen = self.strategy.evaluate(current_round, parameters=self.parameters)
#             if res_cen is not None:
#                 loss_cen, metrics_cen = res_cen
#                 log(
#                     INFO,
#                     "fit progress: (%s, %s, %s, %s)",
#                     current_round,
#                     loss_cen,
#                     metrics_cen,
#                     timeit.default_timer() - start_time,
#                 )
#                 history.add_loss_centralized(server_round=current_round, loss=loss_cen)
#                 history.add_metrics_centralized(
#                     server_round=current_round, metrics=metrics_cen
#                 )

#             # Evaluate model on a sample of available clients
#             res_fed = self.evaluate_round(server_round=current_round, timeout=timeout)
#             if res_fed is not None:
#                 loss_fed, evaluate_metrics_fed, _ = res_fed
#                 if loss_fed is not None:
#                     history.add_loss_distributed(
#                         server_round=current_round, loss=loss_fed
#                     )
#                     history.add_metrics_distributed(
#                         server_round=current_round, metrics=evaluate_metrics_fed
#                     )

#         # Bookkeeping
#         end_time = timeit.default_timer()
#         elapsed = end_time - start_time
#         log(INFO, "FL finished in %s", elapsed)
#         return history
    

    

# def evaluate(model_params):
#     model = fb.LogReg()
#     torch_weights = torch.from_numpy(model_params)
#     model.load_state_dict({"weight"})

def param_to_model(parameters):
    parameters = param_to_ndarr(parameters)
    state_dict = OrderedDict()
    model = LogReg()
    keys = model.state_dict().keys()
    for key, param in zip(keys, parameters):
        state_dict[key] = torch.tensor(param)
    model.load_state_dict(state_dict,strict=True)

def weighted_average(metrics):
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples,_ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}
if __name__ == "__main__":
    # my_server = MyServer(client_manager=client_manager)
    # global_history = fl.server.start_server(server_address="0.0.0.0:8080", server=my_server,config=server_config)
    # param_to_model(my_server.parameters)
    server = fl.server.start_server(server_address = "0.0.0.0:8080",config=server_config,
                           strategy=fl.server.strategy.FedAvg(evaluate_metrics_aggregation_fn=weighted_average))
    # model = server.get_parameters()
    # print(model)


    
    # model_parameters = param_to_ndarr(parameters = my_server.parameters)
    # print(model_parameters)
    # evaluate(model_parameters)

    