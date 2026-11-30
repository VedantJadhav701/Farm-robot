# Register the fine-tuned System 2 SLM in the local Ollama registry as pomegranate-slm:3b.
# Downloads the verified Q4_K_M GGUF from HuggingFace if it is not present, checks sha256,
# then runs `ollama create`. Safe to re-run.
$ErrorActionPreference = "Stop"
$Root = Resolve-Path "$PSScriptRoot\..\.."
$GgufDir = Join-Path $Root "models\system2_pomegranate_3b_gguf"
$Gguf = Join-Path $GgufDir "pomegranate-slm-3b-Q4_K_M.gguf"
$Sha = "9bcab1639c82416553b2136d16768502ace770e169bbcce0a18ed9d5d885c466"
$Url = "https://huggingface.co/vedantjadhav701/pomegranate-dual-brain-ai/resolve/main/system2_pomegranate_3b/gguf/pomegranate-slm-3b-Q4_K_M.gguf"

New-Item -ItemType Directory -Force $GgufDir | Out-Null
if (-not (Test-Path $Gguf)) {
    Write-Host "Downloading $Url ..."
    curl.exe -L -C - --retry 5 -o $Gguf $Url
}
$actual = (Get-FileHash $Gguf -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $Sha) { throw "SHA256 mismatch for $Gguf ($actual); delete it and re-run." }

Push-Location (Join-Path $Root "scripts\slm")
try {
    ollama create pomegranate-slm:3b -f Modelfile.pomegranate-slm-3b
} finally {
    Pop-Location
}
ollama show pomegranate-slm:3b
