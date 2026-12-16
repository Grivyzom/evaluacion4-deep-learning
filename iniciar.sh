#!/usr/bin/env bash
# Crea el entorno la primera vez y arranca el servicio en http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt
echo "Abra http://127.0.0.1:8000 en el navegador. Ctrl+C para detener."
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
