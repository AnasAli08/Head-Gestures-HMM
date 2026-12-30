"""Desktop launcher and local HMM server. No pip dependencies."""
import argparse
from functools import lru_cache
import zipfile
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import webbrowser

import hmm

WEB = Path(__file__).resolve().parent
PROFILE = Path.home() / "HeadGesturesHMM-data" / "motions.csv"
MIME = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
        ".css": "text/css", ".wasm": "application/wasm", ".task": "application/octet-stream"}
ASSETS = {"/" + name: WEB / name for name in ("index.html", "style.css", "app.js", "pose.js")}
ASSETS["/"] = WEB / "index.html"
BUNDLE = WEB / "mediapipe.zip"


@lru_cache(maxsize=1)
def camera_files():
    """Read only the bundled tracker assets, in memory, on first camera use."""
    with zipfile.ZipFile(BUNDLE) as archive:
        return {"/" + name: archive.read(name) for name in archive.namelist()
                if name.startswith("vendor/") and Path(name).suffix in MIME}


def as_csv(samples):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["gesture", "trial", "seconds", "pitch_degrees", "yaw_degrees"])
    for label in hmm.LABELS:
        for i, trial in enumerate(samples[label], 1):
            for row in trial:
                writer.writerow([label, i, *row])
    return stream.getvalue()


def read_csv(path):
    data = {label: [[], [], []] for label in hmm.LABELS}
    if path.stat().st_size > 256000:
        raise ValueError("Invalid file size")
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for label, trial, t, p, y in reader:
            if label not in data or trial not in ("1", "2", "3"):
                raise ValueError("Unexpected gesture or trial")
            data[label][int(trial)-1].append([float(t), float(p), float(y)])
    return data


class Session:
    def __init__(self, path=PROFILE):
        self.path, self.warning = path, ""
        self.samples = None
        self.models = hmm.train()
        if path.exists():
            try:
                saved = read_csv(path)
                self.models = hmm.train(saved)
                self.samples = saved
            except (OSError, ValueError, csv.Error):
                self.warning = "Saved samples could not be loaded. Using the starter models."

    def status(self):
        return {"personal": self.samples is not None, "path": str(self.path), "warning": self.warning}

    def train_and_save(self, samples):
        if not isinstance(samples, dict):
            raise hmm.Guidance("Collect all six trials first.")
        models = hmm.train(samples)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".tmp", encoding="utf-8",
                                             dir=self.path.parent, delete=False, newline="") as f:
                temp = Path(f.name)
                f.write(as_csv(samples))
            os.replace(temp, self.path)
        finally:
            if temp and temp.exists():
                temp.unlink()
        self.samples, self.models, self.warning = samples, models, ""
        return self.status()

    def call(self, command, data):
        if command == "status":
            return self.status()
        if command == "classify":
            return hmm.classify(self.models, data.get("rows"))
        if command == "check":
            hmm.training_observations(data.get("label"), data.get("rows"))
            return {"valid": True}
        if command == "train":
            return self.train_and_save(data.get("samples"))
        if command == "export" and self.samples is not None:
            return {"csv": as_csv(self.samples)}
        if command == "reset" and data.get("confirm") is True:
            if self.path.exists():
                self.path.unlink()
            self.models, self.samples, self.warning = hmm.train(), None, ""
            return self.status()
        raise hmm.Guidance("This action isn't available.")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, payload, mime="application/json"):
        if isinstance(payload, dict):
            payload = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Permissions-Policy", "camera=(self), microphone=()")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self' blob:; "
                         "worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = ASSETS.get(self.path)
        if self.headers.get("Host") != self.server.host:
            return self.reply(404, {"error": "Unknown host."})
        if self.path.startswith("/vendor/"):
            resource = camera_files().get(self.path)
            if resource is not None:
                return self.reply(200, resource, MIME[Path(self.path).suffix])
        if not path:
            return self.reply(404, {"error": "Unknown file."})
        raw = path.read_bytes()
        if path.suffix == ".html":
            raw = raw.replace(b"__SESSION_TOKEN__", self.server.token.encode())
        self.reply(200, raw, MIME[path.suffix])

    def do_POST(self):
        if (self.headers.get("Host") != self.server.host or
                self.headers.get("Origin") != "http://" + self.server.host or
                self.headers.get("X-Session") != self.server.token or
                self.headers.get("Content-Type") != "application/json" or
                not self.path.startswith("/api/")):
            return self.reply(403, {"error": "Open the project from its terminal address."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 150000:
                raise hmm.Guidance("Invalid sample size.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError
            with self.server.guard:
                result = self.server.session.call(self.path[5:], data)
            self.reply(200, result)
        except hmm.Guidance as exc:
            self.reply(400, {"error": str(exc)})
        except (ValueError, OverflowError, TypeError):
            self.reply(400, {"error": "Invalid motion samples."})
        except OSError:
            self.reply(500, {"error": "Close the CSV if it is open and check folder permissions."})


def create_server(port=0, profile=PROFILE):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.host = "127.0.0.1:" + str(server.server_port)
    server.token = secrets.token_urlsafe(32)
    server.session = Session(profile)
    server.guard = threading.Lock()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        files = ["index.html", "style.css", "app.js", "pose.js", "mediapipe.zip"]
        if len(camera_files()) != 6:
            raise SystemExit("Incomplete camera bundle.")
        for name in files:
            if not (WEB/name).is_file():
                raise SystemExit("Missing " + name + ". Extract the full ZIP.")
        models = hmm.train()
        for label in hmm.LABELS:
            if hmm.classify(models, hmm.synthetic(label, 117))["label"] != label:
                raise SystemExit("HMM self-check failed.")
        print("Local files found. Both HMMs classified their synthetic test signals.")
        return
    with create_server(args.port) as server:
        url = "http://" + server.host + "/"
        print(f"\nHead Nod and Shake Detection using HMM\nOpen {url} in Edge or Chrome.\n"
              "Keep this terminal open. Press Ctrl+C to stop.\n", flush=True)
        if not args.no_browser:
            try:
                webbrowser.open(url)
            except webbrowser.Error:
                pass
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
