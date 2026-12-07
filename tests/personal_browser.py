"""Exercise personal shortcut storage and recognition in a temporary local profile."""
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from unittest.mock import patch

import uvicorn


def main():
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"GESTURE_DATA_DIR": folder}):
        config = uvicorn.Config("backend.app:app", host="127.0.0.1", port=0, log_level="warning")
        server = uvicorn.Server(config)
        with config.bind_socket() as sock:
            address, port = sock.getsockname()
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 15
                while not server.started:
                    if not thread.is_alive() or time.monotonic() >= deadline:
                        raise RuntimeError("The temporary test app could not start.")
                    time.sleep(0.05)
                subprocess.run(
                    ["node", "tests/browser.cjs", "--personal"],
                    env={**os.environ, "GV_PERSONAL_TEST_URL": f"http://{address}:{port}"},
                    cwd=root, check=True, timeout=120
                )
            finally:
                server.should_exit = True
                thread.join(10)


if __name__ == "__main__":
    main()
