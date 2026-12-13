<#
.SYNOPSIS
    paraOCR v3 — Hardware Auto-Detect Launcher for Windows (PowerShell + Docker Desktop)
.EXAMPLE
    .\scripts\start.ps1              # auto-detect best profile (gpu-vllm / gpu-llama / cpu)
    .\scripts\start.ps1 -Profile gpu-llama
    .\scripts\start.ps1 -Profile cpu
#>
param(
    [ValidateSet("", "gpu-vllm", "gpu-llama", "cpu")]
    [string]$Profile = ""
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker is not installed or not in PATH. Install Docker Desktop: https://docs.docker.com/desktop/install/windows-install/"
    exit 1
}

if ([string]::IsNullOrWhiteSpace($Profile)) {
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvidiaSmi) {
        try {
            $line = (& nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | Select-Object -First 1)
            if ($line) {
                $parts = $line.Split(",") | ForEach-Object { $_.Trim() }
                $gpuName = $parts[0]
                $gpuMem = [int][double]$parts[1]
                $gpuCap = $parts[2]
                $capMajor = [int]($gpuCap.Split(".")[0])
                Write-Host "Detected GPU: $gpuName ($gpuMem MiB VRAM, compute_cap=$gpuCap)"
                if ($capMajor -ge 8 -and $gpuMem -ge 7500) {
                    $Profile = "gpu-vllm"
                } else {
                    $Profile = "gpu-llama"
                }
            } else {
                $Profile = "cpu"
            }
        } catch {
            $Profile = "cpu"
        }
    } else {
        Write-Host "No NVIDIA GPU detected -> using CPU profile (llama.cpp Q4_K_M, ~1.3 GiB RAM)."
        $Profile = "cpu"
    }
}

$port = if ($env:WEBUI_PORT) { $env:WEBUI_PORT } else { "7860" }
Write-Host "Launching paraOCR v3 with Docker Compose profile: $Profile"
Write-Host "Web UI will be available at: http://localhost:$port"

& docker compose --profile $Profile up --build
