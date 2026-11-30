# Register a fine-tuned System 2 model in the local Ollama registry.
#   -Model dslm   (default) pomegranate DSLM v2 1.5B Q8_0 -> pomegranate-dslm:1.5b-q8_0
#   -Model slm3b  legacy 3B LoRA fine-tune Q4_K_M         -> pomegranate-slm:3b
# Downloads the verified GGUF from HuggingFace if missing, checks sha256, then `ollama create`.
param([ValidateSet("dslm", "slm3b")][string]$Model = "dslm")
$ErrorActionPreference = "Stop"
$Root = Resolve-Path "$PSScriptRoot\..\.."
$HF = "https://huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai/resolve/main"

if ($Model -eq "dslm") {
    $Dir = Join-Path $Root "models\pomegranate_dslm"
    $File = "pomegranate-dslm-1.5b-Q8_0.gguf"
    $Sha = "35ea3b5bd0aee99dec4a4e0241dbc8d85605012eea4d9625daa3f813167acfe8"
    $Url = "$HF/pomegranate_dslm/gguf/$File"
    $Tag = "pomegranate-dslm:1.5b-q8_0"
    $Modelfile = "Modelfile.pomegranate-dslm-1.5b-q8"
} else {
    $Dir = Join-Path $Root "models\system2_pomegranate_3b_gguf"
    $File = "pomegranate-slm-3b-Q4_K_M.gguf"
    $Sha = "9bcab1639c82416553b2136d16768502ace770e169bbcce0a18ed9d5d885c466"
    $Url = "$HF/system2_pomegranate_3b/gguf/$File"
    $Tag = "pomegranate-slm:3b"
    $Modelfile = "Modelfile.pomegranate-slm-3b"
}

New-Item -ItemType Directory -Force $Dir | Out-Null
$Gguf = Join-Path $Dir $File
if (-not (Test-Path $Gguf)) {
    Write-Host "Downloading $Url ..."
    curl.exe -L -C - -o $Gguf $Url
}
$actual = (Get-FileHash $Gguf -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $Sha) { throw "SHA256 mismatch for $Gguf ($actual); delete it and re-run." }

Push-Location (Join-Path $Root "scripts\slm")
try {
    ollama create $Tag -f $Modelfile
} finally {
    Pop-Location
}
ollama show $Tag
