$ErrorActionPreference = "Stop"

Write-Host "=== GrabOn Coder Setup ==="

$pyVersion = & python -c "import sys; print('.'.join(map(str, sys.version_info[:2])))"
if ([version]$pyVersion -lt [version]"3.10") {
    Write-Error "Python 3.10+ required (found $pyVersion). Install from python.org."
    exit 1
}

if (-Not (Test-Path "httpx")) {
    Write-Host "Cloning httpx at tag 0.28.1..."
    git clone --quiet https://github.com/encode/httpx.git
    Set-Location httpx
    git checkout --quiet 0.28.1
    Set-Location ..
} else {
    Write-Host "httpx already cloned."
}

if (-Not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}

. .\.venv\Scripts\Activate.ps1

Write-Host "Installing project dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

Write-Host "Installing httpx editable + extras + test deps (for pytest verifier)..."
pip install --quiet -e ".\httpx[brotli,http2,socks,zstd,cli]" trustme pytest-asyncio trio chardet

if (-Not (Test-Path "chroma_db")) {
    Write-Host "Building the httpx code index (~30s)..."
    python indexer.py index --include-tests
} else {
    Write-Host "chroma_db\ already present -- skipping index."
}

if (-Not (Test-Path ".env")) {
    Write-Host ""
    Write-Host "NEXT STEP: copy .env.example to .env and fill in 4 API keys"
    Write-Host "  Copy-Item .env.example .env"
    Write-Host ""
    Write-Host "Free-tier signups:"
    Write-Host "  GEMINI_API_KEY     -> https://aistudio.google.com/apikey"
    Write-Host "  GROQ_API_KEY       -> https://console.groq.com/keys"
    Write-Host "  OPENROUTER_API_KEY -> https://openrouter.ai/keys"
    Write-Host "  CEREBRAS_API_KEY   -> https://cloud.cerebras.ai/"
}

Write-Host ""
Write-Host "Setup complete. Verify with:  python -m verification smoke"
Write-Host "Launch UI with:               streamlit run app.py"
