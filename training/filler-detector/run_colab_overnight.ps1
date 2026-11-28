$ErrorActionPreference = "Continue"
$colab = "C:\Users\RTX 3070\.local\bin\colab.exe"
$work = "D:\Audio Medic\training\filler-detector"
$outDir = Join-Path $work "out"
$runnerLog = Join-Path $work "runner.log"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$ts] $msg" | Tee-Object -FilePath $runnerLog -Append | Out-Null
}

"=== Overnight Colab Runner Started ===" | Set-Content -Path $runnerLog
try {
    Log "Starting colab exec --timeout 0 -f run_fg.py on filler-gpu"
    & $colab --auth adc exec -s filler-gpu --timeout 0 -f (Join-Path $work "run_fg.py") *>> $runnerLog
    $exitCode = $LASTEXITCODE
    Log "colab exec finished with exit code $exitCode"
} catch {
    Log "Exception during colab exec: $_"
} finally {
    Log "Downloading /content/train.log and /content/filler_out/* ..."
    & $colab --auth adc download -s filler-gpu /content/train.log (Join-Path $work "train.log") *>> $runnerLog
    foreach ($f in @("eval_report.json", "filler_detector_fp16.onnx", "filler_detector_int8.onnx", "filler_detector_fp32.onnx", "best_model.pt")) {
        & $colab --auth adc download -s filler-gpu "/content/filler_out/$f" (Join-Path $outDir $f) *>> $runnerLog
    }
    Log "Stopping Colab session filler-gpu to protect compute credits..."
    & $colab --auth adc stop -s filler-gpu *>> $runnerLog
    Log "Runner complete."
}
