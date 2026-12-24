# Federated Learning for Medical Data Classification

An independent research implementation comparing centralized and federated machine learning across breast, lung, and urinary biomarker datasets. The project investigates whether multiple data partitions can collaboratively train PyTorch classifiers without combining their raw datasets.
The repository implements centralized baselines and Flower-based two-client and five-client experiments. Clients perform local training and exchange model parameters with a server that applies federated averaging (`FedAvg`).

## Research Recognition

- **1st Place**, Greater San Diego Science and Engineering Fair — Research in Computational Biology

## Research Scope

| Dataset | Task | Model architecture | Experimental configurations |
|---|---|---|---|
| Breast cancer | Malignant vs. benign | Linear sigmoid logistic model; 30 → 16 → 1 neural network | Centralized; 2-client; 5-client splits |
| Lung genomic/clinical | Binary clinical classification | Logistic model using 989 input features | Centralized; 2-client; 5-client splits |
| Urinary biomarkers | Three-class pancreatic diagnosis | 6 → 4 → 3 neural network with softmax | Centralized; 2-client; 5-client splits |


## Technical Approach
### Centralized baselines
The baseline scripts load CSV data, encode labels, construct PyTorch `TensorDataset` and `DataLoader` objects, train with Adam or SGD, and report test accuracy. Binary tasks use sigmoid outputs and binary cross-entropy; the urine task uses one-hot labels and cross-entropy.
### Federated architecture
The implementation uses Flower's `NumPyClient` interface:

1. The server initializes the global model and sends parameters to participating clients.
2. Each client converts parameters into a PyTorch `state_dict`.
3. The client trains locally on its partition for a configured number of epochs.
4. Updated NumPy parameters are returned to the server with the local training-set size.
5. The server applies FedAvg across client updates.
6. Clients evaluate the global parameters and return weighted accuracy metrics.

The shared split scripts partition each dataset into contiguous blocks, then divide each block approximately 70% for local training and 30% for local testing. This partitioning is suitable for prototype experiments but is not randomized or stratified.

## Verified Experimental Outputs

Quantitative results below are taken directly from saved Jupyter notebook outputs:

| Experiment | Recorded accuracy |
|---|---:|
| Lung centralized baseline | 70.91% |
| Urine centralized baseline | 85.21% |
| Flower introductory centralized run | 76.92% |

The lung and urine notebooks also contain recorded round-level observations and training plots. No breast notebook or repository artifact provides a final, comparable accuracy metric, so no breast result is reported. The repository does not include separate saved outputs establishing a statistically significant centralized-versus-federated comparison.

## Repository Structure

```text
FL/
├── server.py                 Five-client Flower server
├── Breast/                   Breast cancer baselines and client splits
├── Lung/                     Lung baselines and client splits
├── Urine/                    Urinary biomarker baselines and splits
└── Datasets/                 Supplementary datasets and source documents
Flower_intro/                 Minimal Flower implementation
TensorFlow Federated/         TensorFlow Federated notebooks
```

## Installation

The repository has no dependency lockfile or package metadata. Create an isolated environment and install the libraries used by the scripts:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install flwr torch torchvision numpy pandas scikit-learn matplotlib seaborn jupyter
```

The implementation uses older Flower APIs, including `fl.server.start_server()` and `fl.client.start_numpy_client()`; compatibility with current releases may require updates.

## Running the Experiments

All split scripts use relative paths, so execute them from the corresponding split directory.

### Five-client experiment

Start the repository's five-client server:

```bash
cd FL
python server.py
```

`server.py` requires five available clients and runs 11 server rounds because `ServerConfig` uses `NUM_ROUNDS + 1`, where `NUM_ROUNDS = 10`.

In separate terminals:

```bash
cd FL/Breast/split_5
python client1.py
# Repeat client2.py through client5.py
```

Apply the same pattern to `FL/Lung/split_5` and `FL/Urine/split_5`. Each directory contains five matching client entry points.

### Two-client experiment

The two-client directories contain matching `client1.py` and `client2.py` scripts, but the repository's `FL/server.py` is hard-coded to require five clients. For this configuration, launch a server from `FL/` with `min_available_clients=2` and 10 rounds, then start the two clients:

```bash
python -c "import flwr as fl; fl.server.start_server(server_address='0.0.0.0:8080', config=fl.server.ServerConfig(num_rounds=10), strategy=fl.server.strategy.FedAvg(min_available_clients=2))"
```

### Centralized baselines

Run each baseline from its own directory:

```bash
cd FL/Breast && python baseline.py
cd FL/Lung && python baseline.py
cd FL/Urine && python baseline.py
```

Baseline scripts print test accuracy and generate Matplotlib accuracy, loss, and confusion-matrix views.

## Reproducibility and Limitations

This is a research prototype rather than a production training system. Relative paths, duplicated scripts, and hard-coded model dimensions require execution from the intended directories. The data partitions are contiguous and may not preserve class balance. Current Flower API usage may require compatibility adjustments for newer releases.

The notebooks contain saved outputs and plots, but there is no dependency manifest, experiment configuration file, automated test suite, fixed random-seed policy, or consolidated metrics export. Results should therefore be interpreted as exploratory evidence, not reproducible benchmark claims.
