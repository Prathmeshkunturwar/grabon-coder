#!/usr/bin/env bash
set -e

echo "=== GrabOn Coder Setup ==="

PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || {
    echo "ERROR: Python 3.10+ required. Set PYTHON=python3.12 (or similar) to override."
    exit 1
}

if [ ! -d "httpx" ]; then
    echo "Cloning httpx at tag 0.28.1..."
    git clone --quiet https://github.com/encode/httpx.git
    (cd httpx && git checkout --quiet 0.28.1)
else
    echo "httpx already cloned."
fi

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    "$PY" -m venv .venv
fi

. .venv/bin/activate

echo "Installing project dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

echo "Installing httpx editable + extras + test dependencies (for pytest verifier)..."
pip install --quiet -e './httpx[brotli,http2,socks,zstd,cli]' trustme pytest-asyncio trio chardet

if [ ! -d "chroma_db" ]; then
    echo "Building the httpx code index (~30s)..."
    python indexer.py index --include-tests
else
    echo "chroma_db/ already present — skipping index."
fi

if [ ! -f ".env" ]; then
    echo
    echo "NEXT STEP: copy .env.example to .env and fill in 4 API keys"
    echo "  cp .env.example .env"
    echo
    echo "Free-tier signups:"
    echo "  GEMINI_API_KEY    -> https://aistudio.google.com/apikey"
    echo "  GROQ_API_KEY      -> https://console.groq.com/keys"
    echo "  OPENROUTER_API_KEY-> https://openrouter.ai/keys"
    echo "  CEREBRAS_API_KEY  -> https://cloud.cerebras.ai/"
fi

echo
echo "Setup complete. Verify with:  python -m verification smoke"
echo "Launch UI with:               streamlit run app.py"
