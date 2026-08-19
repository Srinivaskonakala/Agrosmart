"""
run.py — Single entry point to start BOTH servers:
  - Flask  (web UI)  on http://localhost:5000
  - FastAPI (AI API) on http://localhost:8000

NOTE: FastAPI is launched as a subprocess because uvicorn cannot
      reliably run inside a Python thread on Windows (event loop conflict).
"""
import sys
import subprocess
import threading
import signal
import os
from app import app as flask_app
from werkzeug.serving import make_server


# ── Flask Thread ───────────────────────────────────────────
class FlaskThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="Flask-Server")
        self.server = make_server("0.0.0.0", 5000, flask_app)

    def run(self):
        print("  [Flask]   Running on http://localhost:5000")
        self.server.serve_forever()


# ── Main ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  AgroSmart — Starting All Servers")
    print("=" * 55)

    # Start Flask in a background thread
    flask_thread = FlaskThread()
    flask_thread.start()
    print("  [Flask]   Running on http://localhost:5000")

    # Start FastAPI (uvicorn) as a separate subprocess — required on Windows
    print("  [FastAPI] Running on http://localhost:8000")
    fastapi_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main_api:app",
         "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"],
        cwd=os.path.dirname(os.path.abspath(__file__))
    )

    print("\n  Both servers are starting up. Press Ctrl+C to stop.\n")

    try:
        fastapi_proc.wait()   # Block main thread until FastAPI exits
    except KeyboardInterrupt:
        print("\n\n  Shutting down all servers. Goodbye!")
        fastapi_proc.terminate()
        fastapi_proc.wait()

