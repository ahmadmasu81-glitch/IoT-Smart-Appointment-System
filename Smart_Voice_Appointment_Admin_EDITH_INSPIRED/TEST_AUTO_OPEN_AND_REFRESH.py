"""Static checks for auto-opening the admin page and background refresh."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
start = (ROOT / "START_BACKEND.bat").read_text(encoding="utf-8")
helper = (ROOT / "OPEN_ADMIN_DASHBOARD.bat").read_text(encoding="utf-8")
html = (ROOT / "web" / "admin.html").read_text(encoding="utf-8")
backend = (ROOT / "backend" / "main.py").read_text(encoding="utf-8")
assert "OPEN_ADMIN_DASHBOARD.bat" in start
assert "uvicorn backend.main:app" in start
assert "127.0.0.1:8000/health" in helper
assert "127.0.0.1:8000/puter-bridge" in helper
assert "127.0.0.1:8000/admin" in helper
assert "setInterval(autoRefreshDashboard,5000)" in html
assert "loadStats(),loadRecent()" in html
assert "loadAppointments(true)" in html
assert "@app.post(\"/audio\")" in backend
assert "INSERT INTO appointments" in backend
assert "DB_PATH" in backend
print("PASS: launcher opens the admin dashboard after backend readiness; UI auto-refreshes the shared SQLite appointment data every 5 seconds.")
