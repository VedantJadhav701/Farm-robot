# Register the fine-tuned System 2 model (pomegranate DSLM v2 1.5B Q8_0) in the local Ollama
# registry as pomegranate-dslm:1.5b-q8_0.
# Downloads the verified GGUF from HuggingFace if missing, checks sha256, then `ollama create`.
$ErrorActionPreference = "Stop"
$Root = Resolve-Path "$PSScriptRoot\..\.."
$HF = "https://huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai/resolve/main"

$Dir = Join-Path $Root "models\pomegranate_dslm"
$File = "pomegranate-dslm-1.5b-Q8_0.gguf"
$Sha = "35ea3b5bd0aee99dec4a4e0241dbc8d85605012eea4d9625daa3f813167acfe8"
$Url = "$HF/pomegranate_dslm/gguf/$File"
$Tag = "pomegranate-dslm:1.5b-q8_0"
$Modelfile = "Modelfile.pomegranate-dslm-1.5b-q8"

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
