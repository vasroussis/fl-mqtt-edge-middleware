# Dynamic Pub/Sub Federated Learning Middleware

A distributed AIoT application that uses MQTT Publish/Subscribe to manage
dynamic client participation in Federated Learning (FL) tasks.

## Project Layout

```
project/
├── docker-compose.yml        # EMQX broker + server + 3 clients
├── Dockerfile                # Shared FL image (dependencies installed once)
├── .env                      # Runtime settings (broker, topics, hyperparams)
├── config.py                 # Centralized Python config (mounted to /app)
├── data/                     # Shared dataset volume (auto-downloaded)
├── shared/
│   └── mqtt_client.py        # Shared transport layer (mounted read-only to /shared)
├── client/
│   ├── Dockerfile            # Sets PYTHONPATH=/shared:/app
│   ├── requirements.txt
│   └── fl_client.py          # FL participant: train & publish updates
└── server/
    ├── Dockerfile            # Sets PYTHONPATH=/shared:/app
    ├── requirements.txt
    └── fl_server.py          # FL server: aggregate & broadcast model
```

## MQTT Topic Architecture

| Topic                          | Publisher    | Subscriber   | Purpose                          |
|--------------------------------|--------------|--------------|----------------------------------|
| `fl/system/requirements`       | Server       | All clients  | Training spec (model, classes…)  |
| `fl/clients/join`              | Client       | Server       | Client registration              |
| `fl/clients/leave`             | Client / LWT | Server       | Graceful or unexpected departure |
| `fl/model/global_parameters`   | Server       | All clients  | Global model weights (bytes)     |
| `fl/clients/updates`           | Client       | Server       | Local model weights (bytes)      |
| `fl/clients/updates/meta/<id>` | Client       | Server       | Training metadata (JSON)         |

## Quick Start

```bash
# 1. Start the broker (and wait for the health-check to pass)
docker compose up emqx

# 2. Start everything
docker compose up --build

# 3. Open the EMQX Dashboard
#    -> http://localhost:18083  (admin / public)

# 4. Watch topics live with mosquitto_sub (optional)
mosquitto_sub -h localhost -t "fl/#" -v
```

## CPU Usage

Each client is limited to one PyTorch intra-op thread and one inter-op thread.
Docker Compose also caps each client at `CLIENT_CPU_LIMIT` CPU cores (default
`0.5`, or at most `1.5` cores across three clients). Adjust
`TORCH_NUM_THREADS` and `CLIENT_CPU_LIMIT` in `.env` to tune the limits. These
settings affect training throughput; lower limits can make each round take
longer.

The FL server and clients use one shared Docker image, so PyTorch dependencies
are installed once rather than separately for each service.

Client training runs on a dedicated worker thread so the MQTT network loop can
continue receiving messages and sending acknowledgements while local epochs
run. Model updates use client- and round-specific topics so the server can pair
each client's weights with its metadata. The aggregation timeout defaults to
900 seconds to allow CPU-based training to finish; timed-out rounds aggregate
only complete updates from at least `MIN_CLIENTS_FOR_ROUND` clients, and each
round is finalized at most once.

## Dataset Initialization

Compose runs `dataset_init` before starting the clients. It downloads both
MNIST splits into the host `./data` directory; clients then read that shared
dataset through a read-only mount. On subsequent starts, torchvision reuses
the existing files instead of downloading them again.

## LWT (Last Will & Testament) Behaviour

Each client registers an LWT on `fl/clients/leave` at connection time.
If a client crashes or loses network access, the EMQX broker automatically
publishes the will message so the server can remove it from the active set
without waiting for a TCP timeout.

Graceful disconnects call `BaseMQTTClient.disconnect()`, which publishes a
clean departure message *before* sending MQTT DISCONNECT, so the broker
suppresses the LWT.

## Federated Averaging (FedAvg)

The server implements weighted FedAvg where each client's contribution is
proportional to its local dataset size:

$$w_{\text{global}} = \sum_{i=1}^{K} \frac{n_i}{N} \cdot w_i$$

| Symbol | Meaning |
|--------|---------|
| $K$ | Number of active clients in the current round |
| $w_i$ | Model weights of client $i$ after local training |
| $n_i$ | Number of training samples on client $i$ |
| $N = \sum_{i=1}^{K} n_i$ | Total samples across all clients |

## Data Partitioning

Each client receives a distinct, non-overlapping shard of the dataset:

1. All nodes share the same `PARTITION_SEED` (set in `.env`).
2. A seeded shuffle of the full index list produces a consistent global ordering.
3. The shuffled list is sliced into `TOTAL_CLIENTS` equal chunks; client $i$ takes chunk $i$.

This guarantees zero sample overlap, even distribution, and full reproducibility.

## Extending the System

- **Swap the model**: Replace `SimpleCNN` in both `fl_client.py` and
  `fl_server.py` with any `nn.Module`.
- **Add TLS**: Mount certs into EMQX, set `EMQX_LISTENERS__SSL__DEFAULT__SSL_OPTIONS`
  and point clients at port 8883 with `ssl_context`.
- **Add authentication**: Set `EMQX_AUTHENTICATION__ENABLE: "true"` and
  configure username/password or JWT in the EMQX Dashboard.
- **Non-IID partitioning**: Replace `build_partition_indices` in `fl_client.py`
  with a Dirichlet-sampled split for heterogeneous data simulation.
