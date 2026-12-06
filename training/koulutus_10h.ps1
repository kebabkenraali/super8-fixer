# Automatic 10-hour classifier training. Privacy-safe: only PUBLIC footage + the
# text repair report of the private film (metadata only, never pixels).
# Usage: koulutus_10h.ps1 -Report "D:\path\to\myfilm_repair_report.txt"
param([string]$Report = "")
$ErrorActionPreference = 'Stop'

$root   = 'C:\AI_Projektit\Kaitafilmi korjaus'
$tr     = Join-Path $root 'super8-fixer\training'
$emu    = Join-Path $tr 'emu'
$models = Join-Path $root 'super8-fixer\models'
$log    = Join-Path $root 'koulutus_10h.log'
$state  = Join-Path $root 'koulutus_10h.state'
$report = $Report
if (-not $report) { throw "Give the text repair report: koulutus_10h.ps1 -Report 'film_repair_report.txt'" }
$public = Join-Path $root 'public_8mm_sources'

if (-not (Test-Path $log))   { New-Item -ItemType File -Path $log | Out-Null }
if (-not (Test-Path $state)) { New-Item -ItemType File -Path $state | Out-Null }

function Log([string]$msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    Add-Content -Path $log -Value $line
}

function Py {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Cmd)
    & python @Cmd
    if ($LASTEXITCODE -ne 0) { throw "python exited $LASTEXITCODE : $($Cmd -join ' ')" }
}

function Step([string]$name, [scriptblock]$body) {
    if (Select-String -Path $state -Pattern "^DONE\s+$([regex]::Escape($name))\s*$" -Quiet) {
        Log "SKIP $name"
        return
    }
    Log "START $name"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        & $body
        $sw.Stop()
        Add-Content -Path $state -Value "DONE $name"
        Log "DONE $name ($([int]$sw.Elapsed.TotalMinutes) min)"
    } catch {
        $sw.Stop()
        Log "FAIL $name : $($_.Exception.Message)"
        throw
    }
}

Log "=== 10h training started (session $([System.Diagnostics.Process]::GetCurrentProcess().Id)) ==="

# ---------------------------------------------------------------- 00 verify
Step '00_verify' {
    $code = "import numpy as np; d=np.load(r'$emu\emu_kaitafilmi_like_truth.npz'); print('EMU truth frames', len(d['slip']), 'slip', int((d['kind']>0).sum()), '| source=PUBLIC Wildwood60s, input=TEXT report only')"
    Py '-c' $code
}

# ---------------------------------------------------------------- 01 emulate
Step '01_emulate' {
    Push-Location $emu
    try {
        $srcs = @('KodakCompilation', 'MickeyMouse-RunawayTrain', 'cscrm_00008')
        $outs = @('emu_kf_kodak', 'emu_kf_mickey', 'emu_kf_cscrm')
        $seeds = @(43, 44, 45)
        for ($i = 0; $i -lt 3; $i++) {
            Py (Join-Path $tr 'emulate_from_report.py') '--report' $report `
               '--videos' (Join-Path $public $srcs[$i]) '--out' $outs[$i] `
               '--seed' $seeds[$i] '--compress-to' '20000'
        }
    } finally { Pop-Location }
}

# ---------------------------------------------------------------- 02 train v1
Step '02_train_v1' {
    Push-Location $emu
    try {
        $hard1 = Join-Path $public '_verified\KodakCompilation\kodakcompilation.mp4'
        $hard2 = Join-Path $public '_verified\MickeyMouse-RunawayTrain\Film-42.mp4'
        Py (Join-Path $tr 'train_emulated.py') 'emu_kaitafilmi_like' `
           '--negatives' (Join-Path $public '_verified') '--negatives-per-video' '400' `
           '--hard-negatives' $hard1 $hard2 '--hard-weight' '3' `
           '-o' (Join-Path $tr 'slip_classifier_kf_v1.pt') `
           '--start-from' (Join-Path $models 'slip_classifier.pt') `
           '--steps' '3000' '--lr' '3e-4' '--step-share' '0.25'
    } finally { Pop-Location }
}

# ---------------------------------------------------------------- 03 train v2
Step '03_train_v2' {
    Push-Location $emu
    try {
        $hard1 = Join-Path $public '_verified\KodakCompilation\kodakcompilation.mp4'
        $hard2 = Join-Path $public '_verified\MickeyMouse-RunawayTrain\Film-42.mp4'
        Py (Join-Path $tr 'train_emulated.py') `
           'emu_kaitafilmi_like' 'emu_kf_kodak' 'emu_kf_mickey' 'emu_kf_cscrm' `
           '--negatives' (Join-Path $public '_verified') '--negatives-per-video' '400' `
           '--hard-negatives' $hard1 $hard2 '--hard-weight' '3' `
           '-o' (Join-Path $tr 'slip_classifier_kf_v2.pt') `
           '--start-from' (Join-Path $models 'slip_classifier.pt') `
           '--steps' '4000' '--lr' '3e-4' '--step-share' '0.25'
    } finally { Pop-Location }
}

# ---------------------------------------------------------------- 04 evaluate
Step '04_evaluate' {
    Py (Join-Path $tr 'evaluate_models.py') (Join-Path $root 'arviointi_tulokset.json') `
       (Join-Path $models 'slip_classifier.pt') `
       (Join-Path $tr 'slip_classifier_kf_v1.pt') `
       (Join-Path $tr 'slip_classifier_kf_v2.pt')
}

# ---------------------------------------------------------------- 05 select
Step '05_select' {
    $evalJson = Join-Path $root 'arviointi_tulokset.json'
    $sel = & python (Join-Path $tr 'valitse_malli.py') $evalJson `
            (Join-Path $models 'slip_classifier.pt') `
            (Join-Path $tr 'slip_classifier_kf_v1.pt') `
            (Join-Path $tr 'slip_classifier_kf_v2.pt')
    if ($LASTEXITCODE -ne 0) { throw 'model selection failed' }
    $best = ($sel | Select-Object -Last 1).Trim()
    Set-Content -Path (Join-Path $root 'valittu_malli.txt') -Value $best -Encoding utf8
    Log "selected: $best"
}

# ---------------------------------------------------------------- 06 export
Step '06_export' {
    $best = (Get-Content (Join-Path $root 'valittu_malli.txt') -Raw).Trim()
    $name = [System.IO.Path]::GetFileNameWithoutExtension($best) + '.onnx'
    Py (Join-Path $tr 'export_onnx.py') $best $models '--name' $name
    $code = @"
import onnx, os
p = os.path.join(r'$models', '$name')
onnx.checker.check_model(onnx.load(p))
print('ONNX OK', p)
"@
    Py '-c' $code
    Set-Content -Path (Join-Path $root 'valittu_malli_onnx.txt') -Value (Join-Path $models $name) -Encoding utf8
}

# ---------------------------------------------------------------- 07 regression
Step '07_regression' {
    $cargoLog = Join-Path $root 'cargo_test_10h.log'
    Push-Location (Join-Path $root 'super8-fixer')
    try {
        $cargoExe = (Get-Command cargo -ErrorAction SilentlyContinue).Source
        if (-not $cargoExe) { $cargoExe = 'C:\Users\mipoi\.cargo\bin\cargo.exe' }
        if (-not (Test-Path $cargoExe)) { throw "cargo.exe not found" }
        $old = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try { & $cargoExe test --release 2>&1 | Out-File -FilePath $cargoLog -Encoding utf8 }
        finally { $ErrorActionPreference = $old }
        if ($LASTEXITCODE -ne 0) { throw "cargo test failed ($LASTEXITCODE), see $cargoLog" }
    } finally { Pop-Location }
    $onnx = (Get-Content (Join-Path $root 'valittu_malli_onnx.txt') -Raw).Trim()
    Py (Join-Path $tr 'regression_check.py') (Join-Path $root 'regressio_tulokset.json') $onnx
}

# ---------------------------------------------------------------- 08 docs
Step '08_docs' {
    $prov = Join-Path $models 'KOULUTUS_PROVENANCE.md'
    $txt = @'
# Koulutusdatan provenance — liukumanluokittelija

- **Yksityistä kaitafilmiä ei käytetty.** Kaitafilmin korjausraportti (`kaitafilmi_repair_report.txt`) antoi vain metatiedon: liukujen ajankohdat, luottamukset, viivan sijainnin ja toimenpiteen. Raportista ei luettu kuvaa eikä pikseliä.
- Synteettiset liukumat piirrettiin `emulate_from_report.py`-työkalulla **julkiseen** 8 mm -aineistoon: Wildwood60s, KodakCompilation, MickeyMouse-RunawayTrain, cscrm_00008 (siemenet 42–45).
- Negatiivit: julkiset liukuvapaat lähteet `public_8mm_sources/_verified/` sekä niiden korjausraporttien reunapiirteet (kovat negatiivit).
- Malli ei sisällä yksityistä kuvamateriaalia eikä sitä julkaista ilman lupaa.
'@
    Set-Content -Path $prov -Value $txt -Encoding utf8
    Add-Content -Path (Join-Path $root 'SUUNNITELMA.md') -Value "`n`n## 8. Mallien koulutus 10 h (5.12.2026)`n- Uudet liukumanluokittelijat koulutettu synteettisesti julkisesta aineistosta kaitafilmin tekstiraportin profileilla; yksityistä kuvaa ei käytetty.`n- Tulokset: `KOULUTUS_10H_RAPORTTI.md`, `arviointi_tulokset.json`, `regressio_tulokset.json`.`n- Malli on erillisenä ONNX-tiedostona; oletusmalli vaihdetaan vain luvalla. Ei commitia."
}

# ---------------------------------------------------------------- 09 report
Step '09_report' {
    Py (Join-Path $tr 'kirjoita_raportti.py')
}

Log "=== ALL DONE ==="
