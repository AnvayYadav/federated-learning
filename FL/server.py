import flwr as fl
def weighted_average(metrics):
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples,_ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}

NUM_ROUNDS = 10
NUM_CLIENTS = 5
server_config = fl.server.ServerConfig(num_rounds=NUM_ROUNDS + 1)
server_strat = fl.server.strategy.FedAvg(evaluate_metrics_aggregation_fn=weighted_average,min_available_clients = NUM_CLIENTS)

if __name__ == "__main__":
    server = fl.server.start_server(server_address = "0.0.0.0:8080",config=server_config,strategy=server_strat)