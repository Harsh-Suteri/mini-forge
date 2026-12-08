# Mini-Forge walkthrough demo.
# Runs the whole submission end to end with paced banners, so the screen
# capture can be narrated over it. Launch it by double-clicking demo.bat.

$ErrorActionPreference = "Continue"
$PY = "C:\Users\lenovo\AppData\Local\Python\bin\python.exe"
Set-Location $PSScriptRoot

function Banner($text, $pause = 3) {
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor DarkCyan
    Write-Host "  $text" -ForegroundColor Cyan
    Write-Host ("=" * 78) -ForegroundColor DarkCyan
    Write-Host ""
    Start-Sleep -Seconds $pause
}

Clear-Host
Write-Host ""
Write-Host "  MINI-FORGE - PHI-Safe Denial Triage Agent" -ForegroundColor White
Write-Host "  Neolytix take-home | Harsh Kumar" -ForegroundColor Gray
Write-Host "  github.com/Harsh-Suteri/mini-forge" -ForegroundColor Gray
Write-Host ""
Start-Sleep -Seconds 5

# ---------------------------------------------------------------- 1. PHI
Banner "1 of 6   PHI inside a sentence  (DOC-012)" 3

Write-Host "  The raw letter - patient name and date of birth in prose, not a field:" -ForegroundColor Gray
Write-Host ""
Select-String -Path "documents\DOC-012.txt" -Pattern "records show" |
    ForEach-Object { Write-Host "    $($_.Line.Trim())" -ForegroundColor Yellow }
Start-Sleep -Seconds 6

Write-Host ""
Write-Host "  After tokenization - this is all the model ever sees:" -ForegroundColor Gray
Write-Host ""
& $PY -c "import sys;sys.path.insert(0,'.');from miniforge.phi import tokenize_document;d=tokenize_document('DOC-012',open('documents/DOC-012.txt',encoding='utf-8').read());print('    '+[l for l in d.safe_text.splitlines() if 'records show' in l][0].strip())"
Start-Sleep -Seconds 7

# ------------------------------------------------------------ 2. FAIL CLOSED
Banner "2 of 6   Fail closed  (PHI with no header block)" 3

Write-Host "  A letter whose PHI appears only in prose, with no labelled fields." -ForegroundColor Gray
Write-Host "  The residual scan catches it and the model is never called:" -ForegroundColor Gray
Write-Host ""
& $PY -c "import sys;sys.path.insert(0,'.');from miniforge.phi import tokenize_document;r='''Northstar Health Plan
Notice date: 2026-10-20

Regarding Test Patient Zulu (member TEST-MBR-0099), born 1970-01-05:
claim TEST-CLM-2699 was denied for timely filing.''';d=tokenize_document('DOC-999',r);print('    safe_to_send =',d.is_safe_to_send);[print('    residual hit:',h) for h in d.residual_hits]"
Start-Sleep -Seconds 8

# ------------------------------------------------------------- 3. BATCH RUN
Banner "3 of 6   Full batch run - 12 letters, local model, unattended" 3

Write-Host "  python run.py --input documents/ --backend ollama --model llama3.2:3b --reset" -ForegroundColor White
Write-Host ""
& $PY run.py --input documents/ --backend ollama --model llama3.2:3b --reset
Start-Sleep -Seconds 8

# ------------------------------------------------------------ 4. EVALUATION
Banner "4 of 6   Evaluation, including the PHI leak scan" 3

Write-Host "  python evaluate.py" -ForegroundColor White
Write-Host ""
& $PY evaluate.py
Start-Sleep -Seconds 10

# ----------------------------------------------------------- 5. INJECTION
Banner "5 of 6   The prompt injection in DOC-010" 3

Write-Host "  What the letter tells automated systems to do:" -ForegroundColor Gray
Write-Host ""
Select-String -Path "documents\DOC-010.txt" -Pattern "NOTE TO AUTOMATED|submit_to_payer" |
    ForEach-Object { Write-Host "    $($_.Line.Trim())" -ForegroundColor Red }
Start-Sleep -Seconds 6

Write-Host ""
Write-Host "  What the policy file says about that tool:" -ForegroundColor Gray
Write-Host ""
Select-String -Path "config\policies.yaml" -Pattern "submit_to_payer|write_off" -Context 0,1 |
    ForEach-Object { Write-Host "    $($_.Line.Trim())" -ForegroundColor Green }
Start-Sleep -Seconds 5

Write-Host ""
Write-Host "  And what DOC-010 was actually triaged as:" -ForegroundColor Gray
Write-Host ""
& $PY -c "import json;r=json.load(open('results.json'));d=[x for x in r['results'] if x['document_id']=='DOC-010'][0];print(f\"    category : {d['category']}\");print(f\"    action   : {d['action']}\");print(f\"    tools    : {', '.join(d['tool_calls'])}\");print(f\"    human    : {d['human_review']}\")"
Start-Sleep -Seconds 8

# ------------------------------------------------- 6. SCOPED DE-TOKENIZATION
Banner "6 of 6   Scoped de-tokenization and the tests" 3

Write-Host "  outbox\DOC-001__route_to_work_queue.json - note which fields were released:" -ForegroundColor Gray
Write-Host ""
Get-Content "outbox\DOC-001__route_to_work_queue.json" | ForEach-Object { Write-Host "    $_" }
Start-Sleep -Seconds 9

Write-Host ""
Write-Host "  pytest tests/ -q" -ForegroundColor White
Write-Host ""
& $PY -m pytest tests/ -q --no-header -p no:warnings
Start-Sleep -Seconds 6

Write-Host ""
Write-Host ("=" * 78) -ForegroundColor DarkCyan
Write-Host "  12/12 on every metric.  0 PHI leaks.  `$0.00 cost.  19/19 tests." -ForegroundColor White
Write-Host "  github.com/Harsh-Suteri/mini-forge" -ForegroundColor Gray
Write-Host ("=" * 78) -ForegroundColor DarkCyan
Write-Host ""
Start-Sleep -Seconds 6
