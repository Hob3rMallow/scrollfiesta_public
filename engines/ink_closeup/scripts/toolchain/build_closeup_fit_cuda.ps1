# Build alongside ink_closeup.exe in a Windows x64 Visual Studio developer shell with CUDA 13.
# The PRO 4000 Blackwell release disables FMA to preserve the CPU fit's accumulation order.
param([Parameter(Mandatory = $true)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path (Join-Path $PSScriptRoot '../../src/flatten/cuda/fit_backend.cu')).Path
$destination = New-Item -Path $OutputDirectory -ItemType Directory -Force
Push-Location -LiteralPath $destination.FullName
try {
    & nvcc -O3 -std=c++17 -arch=sm_120 --fmad=false --shared --cudart=static -o closeup_fit_cuda.dll $source
    if ($LASTEXITCODE -ne 0) { throw "nvcc exited with code $LASTEXITCODE" }
    Get-FileHash -Algorithm SHA256 -LiteralPath closeup_fit_cuda.dll
} finally {
    Pop-Location
}
