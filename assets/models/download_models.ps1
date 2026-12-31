$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

function Get-VerifiedFile {
    param(
        [string]$FileName,
        [string]$PrimaryUrl,
        [string]$FallbackUrl,
        [string]$ExpectedSha256
    )

    $dest = Join-Path $ScriptDir $FileName
    $tmp = "$dest.tmp"

    if ((Test-Path $dest) -and -not [string]::IsNullOrEmpty($ExpectedSha256)) {
        $existingHash = (Get-FileHash -Path $dest -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($existingHash -eq $ExpectedSha256) {
            Write-Host "[ok] $FileName already present and verified."
            return
        }
    }

    Write-Host "[downloading] $FileName ..."
    try {
        Invoke-WebRequest -Uri $PrimaryUrl -OutFile $tmp -UseBasicParsing
    }
    catch {
        Write-Host "[fallback] primary failed; trying Hugging Face mirror..."
        Invoke-WebRequest -Uri $FallbackUrl -OutFile $tmp -UseBasicParsing
    }

    $size = (Get-Item $tmp).Length
    if ($size -lt 102400) {
        Remove-Item -Force $tmp -ErrorAction SilentlyContinue
        throw "Downloaded $FileName is unexpectedly small ($size bytes - possibly an LFS pointer)."
    }

    if (-not [string]::IsNullOrEmpty($ExpectedSha256)) {
        $actualHash = (Get-FileHash -Path $tmp -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $ExpectedSha256) {
            Remove-Item -Force $tmp -ErrorAction SilentlyContinue
            throw "Checksum mismatch for $FileName. Expected $ExpectedSha256, got $actualHash"
        }
        Write-Host "[verified] $FileName (SHA-256 OK)"
    }
    else {
        Write-Host "[saved] $FileName ($size bytes; optional variant, no pinned hash)"
    }

    Move-Item -Path $tmp -Destination $dest -Force
}

Get-VerifiedFile `
    -FileName "palm_detection_mediapipe_2023feb.onnx" `
    -PrimaryUrl "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" `
    -FallbackUrl "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx" `
    -ExpectedSha256 "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"

Get-VerifiedFile `
    -FileName "handpose_estimation_mediapipe_2023feb.onnx" `
    -PrimaryUrl "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" `
    -FallbackUrl "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx" `
    -ExpectedSha256 "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"

Get-VerifiedFile `
    -FileName "hand_net_int8.onnx" `
    -PrimaryUrl "https://huggingface.co/joydeepd900/airbornesis-handnet/resolve/6e96fd79d12db6763886a1396b264871a1c17bdb/hand_net_int8.onnx" `
    -FallbackUrl "https://huggingface.co/joydeepd900/airbornesis-handnet/resolve/main/hand_net_int8.onnx" `
    -ExpectedSha256 "04dda4a180fcce05ee8bc62b328686a62c97ededef3acb0113f20920a8392596"

Write-Host "All requested ONNX models are ready in $ScriptDir"
