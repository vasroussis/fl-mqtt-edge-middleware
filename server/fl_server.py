
"""
server/fl_server.py  --  Central FL aggregation server.

Import path resolution (PYTHONPATH=/shared:/app)
-------------------------------------------------
  from mqtt_client import BaseMQTTClient  ->  /shared/mqtt_client.py
  import config                           ->  /app/config.py
"""

from __future__ import annotations

import io
import logging
import os
import time
from typing import Any

import paho.mqtt.client as mqtt
import torch
import torch.nn as nn

import config
from mqtt_client import BaseMQTTClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mirror of the client-side model (must stay in sync with fl_client.py)
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# FL Server
# ---------------------------------------------------------------------------
class FLServer(BaseMQTTClient):
    """
    Central aggregation server.

    Lifecycle
    ---------
    1. on_connected()  -> broadcast training requirements (retained)
    2. _handle_join()  -> track active clients; start round when threshold met
    3. _handle_update_meta() -> collect updates; FedAvg when all clients reported
    4. _start_round()  -> distribute current global model
    5. _aggregate()    -> weighted FedAvg -> next round
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("broker_host", config.MQTT_BROKER_HOST)
        kwargs.setdefault("broker_port", config.MQTT_BROKER_PORT)
        kwargs.setdefault("keepalive", config.MQTT_KEEPALIVE)
        super().__init__(**kwargs)

        self.min_clients      = config.MIN_CLIENTS_FOR_ROUND
        self.agg_timeout      = config.AGGREGATION_TIMEOUT_S
        self.fl_round         = 0

        # Active cluster:  client_id -> join metadata dict
        self.active_clients: dict[str, dict] = {}

        # Per-round buffers
        self._update_weights: dict[str, bytes] = {}
        self._update_meta:    dict[str, dict]  = {}
        self._round_start_ts: float | None     = None
        self._latest_raw_update: bytes | None  = None

        self.device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_model = SimpleCNN(config.NUM_CLASSES).to(self.device)
        logger.info("[SERVER] FLServer initialised on %s", self.device)

    # ------------------------------------------------------------------
    # Subscriptions
    # ------------------------------------------------------------------
    def topics_to_subscribe(self) -> list[str]:
        return [
            config.TOPIC_JOIN,
            config.TOPIC_LEAVE,
            config.TOPIC_LOCAL_UPDATE,
            f"{config.TOPIC_LOCAL_UPDATE}/meta/#",
        ]

    # ------------------------------------------------------------------
    # Connection hook
    # ------------------------------------------------------------------
    def on_connected(self) -> None:
        self._broadcast_requirements()

    # ------------------------------------------------------------------
    # Message dispatcher
    # ------------------------------------------------------------------
    def on_message(self, topic: str, payload: Any, msg: mqtt.MQTTMessage) -> None:
        if topic == config.TOPIC_JOIN:
            self._handle_join(payload)
        elif topic == config.TOPIC_LEAVE:
            self._handle_leave(payload)
        elif topic == config.TOPIC_LOCAL_UPDATE and isinstance(payload, bytes):
            # Binary weights arrive here; correlated by next metadata message
            self._latest_raw_update = payload
        elif topic.startswith(f"{config.TOPIC_LOCAL_UPDATE}/meta/"):
            client_id = topic.split("/")[-1]
            self._handle_update_meta(client_id, payload)
        else:
            logger.debug("[MSG] Unhandled topic '%s'", topic)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _handle_join(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        cid = payload.get("client_id")
        if not cid:
            return
        self.active_clients[cid] = payload
        logger.info("[JOIN] '%s' joined  (cluster size=%d)", cid, len(self.active_clients))

        if len(self.active_clients) >= self.min_clients and self.fl_round == 0:
            self._start_round()

    def _handle_leave(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        cid = payload.get("client_id")
        if cid and cid in self.active_clients:
            del self.active_clients[cid]
            logger.info(
                "[LEAVE] '%s' departed (reason=%s, cluster size=%d)",
                cid, payload.get("reason"), len(self.active_clients),
            )

    def _handle_update_meta(self, client_id: str, meta: Any) -> None:
        if not isinstance(meta, dict):
            return

        # Pair the most recent binary blob with this metadata sender
        raw = self._latest_raw_update
        if raw is not None:
            self._update_weights[client_id] = raw
            self._latest_raw_update = None

        self._update_meta[client_id] = meta
        logger.info(
            "[UPDATE] '%s'  loss=%.4f  acc=%.4f  samples=%d",
            client_id,
            meta.get("loss", 0.0),
            meta.get("accuracy", 0.0),
            meta.get("num_samples", 0),
        )

        if set(self._update_weights.keys()) >= set(self.active_clients.keys()):
            self._aggregate()

    # ------------------------------------------------------------------
    # Round management
    # ------------------------------------------------------------------
    def _broadcast_requirements(self) -> None:
        req = {
            "num_classes":   config.NUM_CLASSES,
            "total_clients": config.TOTAL_CLIENTS,
            "model":         "SimpleCNN",
            "partition_seed": config.PARTITION_SEED,
            "timestamp":     time.time(),
        }
        # retain=True so late-joining clients receive the spec immediately
        self.publish(config.TOPIC_REQUIREMENTS, req, qos=config.QOS_AT_LEAST_ONCE, retain=True)
        logger.info("[REQ] Broadcast training requirements (retained)")

    def _start_round(self) -> None:
        self.fl_round       += 1
        self._update_weights = {}
        self._update_meta    = {}
        self._round_start_ts = time.time()
        logger.info(
            "[ROUND %d] Starting with clients: %s",
            self.fl_round, list(self.active_clients.keys()),
        )

        buffer = io.BytesIO()
        torch.save(self.global_model.state_dict(), buffer)
        self.publish(
            topic   = config.TOPIC_GLOBAL_PARAMS,
            payload = buffer.getvalue(),
            qos     = config.QOS_AT_LEAST_ONCE,
        )
        logger.info(
            "[ROUND %d] Distributed global model (%d bytes)",
            self.fl_round, buffer.tell(),
        )

    # ------------------------------------------------------------------
    # FedAvg aggregation:  w_global = sum_i (n_i / N) * w_i
    # ------------------------------------------------------------------
    def _aggregate(self) -> None:
        n_updates = len(self._update_weights)
        logger.info("[AGG] Aggregating %d client updates (FedAvg) ...", n_updates)

        total_samples    = sum(
            m.get("num_samples", 1) for m in self._update_meta.values()
        )
        aggregated_state = None

        for cid, raw in self._update_weights.items():
            n_i    = self._update_meta[cid].get("num_samples", 1)
            weight = n_i / total_samples

            state_dict = torch.load(io.BytesIO(raw), map_location=self.device)

            if aggregated_state is None:
                aggregated_state = {k: v * weight for k, v in state_dict.items()}
            else:
                for k in aggregated_state:
                    aggregated_state[k] += state_dict[k] * weight

        self.global_model.load_state_dict(aggregated_state)
        elapsed = time.time() - (self._round_start_ts or time.time())
        logger.info(
            "[ROUND %d] Aggregation complete in %.1fs  (total_samples=%d)",
            self.fl_round, elapsed, total_samples,
        )

        if len(self.active_clients) >= self.min_clients:
            self._start_round()
        else:
            logger.info("[SERVER] Cluster below threshold – waiting for more clients.")

    # ------------------------------------------------------------------
    # Main loop  (also enforces aggregation timeout)
    # ------------------------------------------------------------------
    def main_loop(self) -> None:
        logger.info("[SERVER] Entering main loop")
        while True:
            time.sleep(5)
            if (
                self._round_start_ts is not None
                and time.time() - self._round_start_ts > self.agg_timeout
                and self._update_weights
            ):
                logger.warning(
                    "[ROUND %d] Timeout – aggregating with %d/%d updates",
                    self.fl_round,
                    len(self._update_weights),
                    len(self.active_clients),
                )
                self._aggregate()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    server = FLServer(client_id=os.environ.get("CLIENT_ID", "fl_server"))
    server.run_forever()
