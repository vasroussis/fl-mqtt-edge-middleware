# Dynamic Pub/Sub Federated Learning Middleware

A distributed AIoT application that uses MQTT Publish/Subscribe to manage
dynamic client participation in Federated Learning (FL) tasks.

## Project Layout

```
project/
├── docker-compose.yml        # EMQX broker + server + 3 clients
├── data/                     # Shared dataset volume (auto-downloaded)
├── client/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── mqtt_client.py        # ← BASE CLASS (shared transport layer)
│   └── fl_client.py          # FL participant: train & publish updates
└── server/
    ├── Dockerfile
    ├── requirements.txt
    ├── mqtt_client.py        # copy of the base class
    └── fl_server.py          # FL server: aggregate & broadcast model
```

## MQTT Topic Architecture

| Topic                          | Publisher | Subscriber   | Purpose                         |
|--------------------------------|-----------|--------------|----------------------------------|
| `fl/system/requirements`       | Server    | All clients  | Training spec (model, classes…) |
| `fl/clients/join`              | Client    | Server       | Client registration              |
| `fl/clients/leave`             | Client / LWT | Server    | Graceful or unexpected departure |
| `fl/model/global_parameters`   | Server    | All clients  | Global model weights (bytes)     |
| `fl/clients/updates`           | Client    | Server       | Local model weights (bytes)      |
| `fl/clients/updates/meta/<id>` | Client    | Server       | Training metadata (JSON)         |

## Quick Start

```bash
# 1. Start the broker (and wait for the health-check to pass)
docker compose up emqx

# 2. Start everything
docker compose up --build

# 3. Open the EMQX Dashboard
#    → http://localhost:18083  (admin / public)

# 4. Watch topics live with mosquitto_sub (optional)
mosquitto_sub -h localhost -t "fl/#" -v
```

## LWT (Last Will & Testament) Behaviour

Each client registers an LWT on `fl/clients/leave` at connection time.
If a client crashes or loses network access, the EMQX broker automatically
publishes the will message so the server can remove it from the active set
without waiting for a TCP timeout.

Graceful disconnects call `BaseMQTTClient.disconnect()`, which publishes a
clean departure message *before* sending MQTT DISCONNECT, so the broker
suppresses the LWT.

## Federated Averaging (FedAvg)

The server implements weighted FedAvg:

```
w_global = Σ (n_i / N) * w_i
```

where `n_i` is the number of training samples on client *i* and
`N = Σ n_i` is the total.

## Extending the System

- **Swap the model**: Replace `SimpleCNN` in both `fl_client.py` and
  `fl_server.py` with any `nn.Module`.
- **Add TLS**: Mount certs into EMQX, set `EMQX_LISTENERS__SSL__DEFAULT__SSL_OPTIONS`
  and point clients at port 8883 with `ssl_context`.
- **Add authentication**: Set `EMQX_AUTHENTICATION__ENABLE: "true"` and
  configure username/password or JWT in the EMQX Dashboard.
