from pathlib import Path
import argparse
import json
import threading
import time
from urllib.request import urlopen
import webbrowser
import uvicorn


def ready(url):
    try:
        with urlopen(url + "/api/languages", timeout=1) as response:
            return {m["id"] for m in json.load(response)} == {"asl", "isl"}
    except (OSError, ValueError, KeyError, TypeError):
        return False


def open_when_ready(url):
    for _ in range(60):
        if ready(url):
            webbrowser.open(url)
            return
        time.sleep(0.25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the local Gesture Vocalizer workspace"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--open", action="store_true", help="Open the app in your default browser"
    )
    args = parser.parse_args()
    port = args.port
    if not (Path(__file__).parent / "frontend/dist/index.html").is_file():
        raise SystemExit("Build the frontend first. Follow Setup in README.md.")
    print(f"Open http://127.0.0.1:{port} in your browser.", flush=True)
    if args.open:
        url = f"http://127.0.0.1:{port}"
        if ready(url):
            webbrowser.open(url)
            raise SystemExit(0)
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("backend.app:app", host="127.0.0.1", port=port)
