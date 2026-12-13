"""Unload every loaded oMLX model so the next run starts with free memory."""

from evals.common import OmlxClient


def main() -> None:
    client = OmlxClient()
    status = client.session.get(f"{client.base_url}/v1/models/status", timeout=30).json()
    for m in status["models"]:
        if m["loaded"]:
            client.unload(m["id"])
            print("unloaded", m["id"])


if __name__ == "__main__":
    main()
