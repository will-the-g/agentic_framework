# The long check, over and over, until the plan lets a chunk through.
#
# The provider's token plan refuses calls for a while and then lets them through
# again, so the check is run until it passes. Each attempt is bounded by the
# call cap of the stage, and the log says what every attempt did.

$ErrorActionPreference = "Continue"
$root = "C:\Users\wgatl\Documents\CPSC\PersonalProjects_2026\agentic_framework\evals"
$python = "$root\.venv\Scripts\python.exe"
$log = "$root\runs\long_check_loop.log"

for ($i = 1; $i -le 40; $i++) {
    Add-Content $log "$(Get-Date -Format 'HH:mm:ss') the long check, attempt $i"
    & $python -m live_baseline --long-check *>> $log
    if (Test-Path "$root\runs\long_check.md") {
        $text = Get-Content "$root\runs\long_check.md" -Raw
        if ($text -notmatch "FAIL") {
            Add-Content $log "$(Get-Date -Format 'HH:mm:ss') the long check passed"
            break
        }
    }
    Start-Sleep -Seconds 900
}
Add-Content $log "$(Get-Date -Format 'HH:mm:ss') the loop of the long check is done"
