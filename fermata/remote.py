"""Policy over a local socket: the simulator (SAPIEN container) and the model (torch/lerobot env) live in different Python
environments, so evaluation talks to a ``Policy`` through ``RemotePolicy``. Loopback only; the authkey is a shared secret
passed through the environment (``FERMATA_AUTHKEY``) or an argument."""
from __future__ import annotations

import os
from multiprocessing.connection import Client, Listener

HOST = "127.0.0.1"


def _key(authkey):
    return (authkey or os.environ.get("FERMATA_AUTHKEY", "fermata")).encode()


def serve(policy, port: int, authkey: str | None = None, ready=None):
    """Serve ``policy`` to one client after another (a client ends its session by sending ``None``); stop with Ctrl-C/SIGTERM."""
    with Listener((HOST, port), authkey=_key(authkey)) as listener:
        if ready:
            ready()
        while True:
            with listener.accept() as conn:
                try:
                    while (msg := conn.recv()) is not None:
                        kind, payload = msg
                        if kind == "reset":
                            getattr(policy, "reset", lambda *_: None)(payload)
                            conn.send(None)
                        elif kind == "predict_batch":
                            conn.send(policy.predict_batch(payload))
                        else:
                            conn.send(policy.predict(payload))
                except EOFError:
                    pass


class RemotePolicy:
    def __init__(self, port: int, authkey: str | None = None):
        self.conn = Client((HOST, port), authkey=_key(authkey))

    def reset(self, episode_id=None):
        self.conn.send(("reset", episode_id))
        self.conn.recv()

    def predict(self, obs):
        self.conn.send(("predict", obs))
        return self.conn.recv()

    def predict_batch(self, observations):
        self.conn.send(("predict_batch", observations))
        return self.conn.recv()

    def close(self):
        self.conn.send(None)
        self.conn.close()
