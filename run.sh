#!/usr/bin/env bash
# Setup + jalankan SIAGA-SBY (backend + frontend statis) untuk demo lokal.
set -e
cd "$(dirname "$0")/backend"
pip install -r requirements.txt
python -m app.ml.train_models
echo ">> Backend API di http://localhost:8000 (docs: /docs)"
echo ">> Buka terminal lain lalu: cd frontend && python -m http.server 8080"
uvicorn app.main:app --port 8000
