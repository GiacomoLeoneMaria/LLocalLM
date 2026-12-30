"""`llocalm`: build the UI if needed, start the server, open the browser."""

import argparse
import logging
import shutil
import subprocess
import threading
import webbrowser
from pathlib import Path

import uvicorn

WEB = Path(__file__).resolve().parent.parent / "web"


def build_web(force: bool = False) -> None:
    if ((WEB / "dist" / "index.html").exists() and not force) or not (WEB / "package.json").exists():
        return
    npm = shutil.which("npm")
    if not npm:
        print("npm not found: the UI will not be served (the API still works).")
        return
    print("Building the web UI…")
    try:
        if not (WEB / "node_modules").exists():
            subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=WEB, check=True)
        subprocess.run([npm, "run", "build"], cwd=WEB, check=True)
    except subprocess.CalledProcessError:
        print("UI build failed: starting the API only.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Local interface for your models.")
    parser.add_argument("--host", help="address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, help="port (default 4000)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--rebuild-ui", action="store_true", help="rebuild the web UI")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    build_web(force=args.rebuild_ui)

    from .server import ENGINE_NAMES, hardware, settings  # imported after the build so the UI gets mounted

    host, port = args.host or settings.host, args.port or settings.port
    settings.host = host  # the name given with --host is a valid way to reach the server
    print(f"\n  LLocaLM · {hardware.description} · engine: {' + '.join(ENGINE_NAMES) or 'none'}")
    print(f"  http://{host}:{port}\n")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [f"http://{host}:{port}"]).start()
    uvicorn.run("llocalm.server:app", host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
