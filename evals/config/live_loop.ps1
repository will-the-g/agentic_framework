# The live phases of the study, one after the other.
#
# The provider's token plan refuses calls for a while and then lets them through
# again, so the runner is resumed until the stage is done. The runner stops at
# the first refusal, writes its manifest and says how to continue, and this loop
# does exactly that, with a pause between the attempts. When the run holds more
# than one key, the runner moves to the next key by itself and this loop only
# steps in when every key is spent.

$ErrorActionPreference = "Continue"
$root = "C:\Users\wgatl\Documents\CPSC\PersonalProjects_2026\agentic_framework\evals"
$python = "$root\.venv\Scripts\python.exe"
$log = "$root\runs\live_loop.log"

function Get-NotDone($stage) {
    $manifest = "$root\runs\logs\$stage\manifest.json"
    if (-not (Test-Path $manifest)) { return 999 }
    $data = Get-Content $manifest -Raw | ConvertFrom-Json
    return @($data.not_done).Count
}

function Run-Stage($stage, $attempts) {
    for ($i = 0; $i -lt $attempts; $i++) {
        $left = Get-NotDone $stage
        if ($left -eq 0) {
            Add-Content $log "$(Get-Date -Format 'HH:mm:ss') ${stage} is done"
            return
        }
        Add-Content $log "$(Get-Date -Format 'HH:mm:ss') ${stage}: $left trial(s) left, attempt $i"
        & $python -m live_baseline --stage $stage --resume *>> $log
        Start-Sleep -Seconds 300
    }
    Add-Content $log "$(Get-Date -Format 'HH:mm:ss') ${stage}: out of attempts"
}

Run-Stage "round0-train" 40
Run-Stage "round0-validation" 20
for ($i = 0; $i -lt 10; $i++) {
    Add-Content $log "$(Get-Date -Format 'HH:mm:ss') the long check, attempt $i"
    & $python -m live_baseline --long-check *>> $log
    Start-Sleep -Seconds 300
}
Add-Content $log "$(Get-Date -Format 'HH:mm:ss') the loop is done"
