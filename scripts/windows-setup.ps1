# Turns a Windows PC into the model server for the supplementary experiment.
# Run in an administrator PowerShell; safe to run again (finished steps are skipped):
#   irm https://raw.githubusercontent.com/doyumin/prism-bench/main/scripts/windows-setup.ps1 | iex
# Leaves behind: the two apps, the models, one EXAONE template file. While the window is open it
# also keeps the PC awake, serves port 1234 and holds one firewall rule; Ctrl+C undoes those three.

function Start-PrismServer {
    $ErrorActionPreference = 'Continue'
    $ProgressPreference = 'SilentlyContinue'
    $repo = 'https://raw.githubusercontent.com/doyumin/prism-bench/main'
    $studio = Join-Path $env:USERPROFILE '.lmstudio'
    $lms = Join-Path $studio 'bin\lms.exe'
    $rule = 'Prism-LMStudio-Tailscale'
    # repository, file, SHA-256 (identical to the files tested on the Mac mini)
    $models = @(
        @('Qwen/Qwen3-8B-GGUF', 'Qwen3-8B-Q4_K_M.gguf', 'd98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785'),
        @('LGAI-EXAONE/EXAONE-Deep-7.8B-GGUF', 'EXAONE-Deep-7.8B-Q4_K_M.gguf', '8336c372a34346a068e6999f7b8281082d598f3d8f6f3be0c16875bc3cbff3ae'),
        @('rinrin0413/Qwen3-Swallow-8B-RL-v0.2-Q4_K_M-GGUF', 'Qwen3-Swallow-8B-RL-v0.2-Q4_K_M.gguf', 'c13f089ca7bb0efac86aaee621b2006aae8829bff3f9a64162813a41b7544f9d'),
        @('lmstudio-community/Olmo-3-7B-Think-GGUF', 'Olmo-3-7B-Think-Q4_K_M.gguf', 'c7fba5ff2a8cd4156eb3daeb873cfd576215f1ef0fe6bbe99dcb1a034e4585f3')
    )

    $me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        Write-Host '관리자 권한이 필요합니다. 시작 버튼 우클릭 > 터미널(관리자)에서 다시 실행해 주세요.' -ForegroundColor Red
        return
    }

    # Keep the PC awake for as long as this window is open; no power setting is changed.
    $power = Add-Type -PassThru -Namespace Prism -Name ("Power" + (Get-Random)) -MemberDefinition `
        '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    [void]$power::SetThreadExecutionState([uint32]2147483649)

    try {
        Write-Host '[1/5] Tailscale' -ForegroundColor Cyan
        $tailscale = Join-Path $env:ProgramFiles 'Tailscale\tailscale.exe'
        if (-not (Test-Path $tailscale)) {
            winget install --id Tailscale.Tailscale -e --accept-package-agreements --accept-source-agreements
        }
        if (-not (Test-Path $tailscale)) { Write-Host 'Tailscale 설치에 실패했습니다.' -ForegroundColor Red; return }
        $ip = $null
        if ((& $tailscale status --json 2>$null | Out-String) -notmatch '"BackendState":\s*"Running"') {
            Write-Host '브라우저가 열리면 맥미니와 같은 계정으로 로그인해 주세요.' -ForegroundColor Yellow
            & $tailscale up
        }
        $ip = & $tailscale ip -4 2>$null | Select-Object -First 1
        if (-not $ip) { Write-Host 'Tailscale에 로그인한 뒤 다시 실행해 주세요.' -ForegroundColor Red; return }

        Write-Host '[2/5] LM Studio' -ForegroundColor Cyan
        $places = @("$env:LOCALAPPDATA\Programs\LM Studio\LM Studio.exe", "$env:ProgramFiles\LM Studio\LM Studio.exe")
        $app = $places | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $app -and -not (Test-Path $lms)) {
            winget install --id ElementLabs.LMStudio -e --scope user --accept-package-agreements --accept-source-agreements
            $app = $places | Where-Object { Test-Path $_ } | Select-Object -First 1
        }
        if ($app -and -not (Get-Process 'LM Studio' -ErrorAction SilentlyContinue)) { Start-Process $app }
        for ($i = 0; -not (Test-Path $lms); $i++) {
            if ($i -eq 0) { Write-Host 'LM Studio 첫 화면이 뜨면 안내를 넘겨 주세요. 모델은 받지 않으셔도 됩니다.' -ForegroundColor Yellow }
            if ($i -ge 120) { Write-Host 'LM Studio를 직접 한 번 연 뒤 다시 실행해 주세요.' -ForegroundColor Red; return }
            Start-Sleep 5
        }

        Write-Host '[3/5] 모델 4개 (약 19GB, 끊기면 이어받습니다)' -ForegroundColor Cyan
        foreach ($m in $models) {
            $dir = Join-Path $studio ('models\' + $m[0].Replace('/', '\'))
            $file = Join-Path $dir $m[1]
            if (-not (Test-Path $file)) {
                New-Item -ItemType Directory -Force $dir | Out-Null
                Write-Host "  $($m[1])"
                & curl.exe -L --fail --retry 20 --retry-delay 5 -C - -o "$file.part" "https://huggingface.co/$($m[0])/resolve/main/$($m[1])"
                if ((Get-FileHash "$file.part" -Algorithm SHA256).Hash -ne $m[2]) {
                    Write-Host '  파일이 완전하지 않습니다. 다시 실행하면 이어받습니다.' -ForegroundColor Red
                    return
                }
                Move-Item "$file.part" $file
            }
            Write-Host "  확인: $($m[1])" -ForegroundColor Green
        }

        Write-Host '[4/5] EXAONE 설정' -ForegroundColor Cyan
        $dir = Join-Path $studio '.internal\user-concrete-model-default-config\LGAI-EXAONE\EXAONE-Deep-7.8B-GGUF'
        $file = Join-Path $dir 'EXAONE-Deep-7.8B-Q4_K_M.gguf.json'
        if (-not (Test-Path $file)) {
            New-Item -ItemType Directory -Force $dir | Out-Null
            & curl.exe -sL --fail -o $file "$repo/configs/lmstudio/EXAONE-Deep-7.8B-Q4_K_M.gguf.json"
        }
        if (-not (Test-Path $file)) { Write-Host 'EXAONE 설정을 받지 못했습니다. 다시 실행해 주세요.' -ForegroundColor Red; return }

        Write-Host '[5/5] 서버' -ForegroundColor Cyan
        if (-not (Get-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue)) {
            New-NetFirewallRule -Name $rule -DisplayName 'Prism LM Studio (Tailscale)' -Direction Inbound `
                -Action Allow -Protocol TCP -LocalPort 1234 -RemoteAddress 100.64.0.0/10 | Out-Null
        }
        & $lms server stop 2>$null
        & $lms server start --port 1234 --bind $ip
        & $lms runtime ls
        & $lms ls
        try { $ok = (Invoke-WebRequest -UseBasicParsing "http://${ip}:1234/v1/models" -TimeoutSec 20).StatusCode -eq 200 } catch { $ok = $false }
        if (-not $ok) { Write-Host '서버가 응답하지 않습니다. 이 화면을 찍어 보내 주세요.' -ForegroundColor Red; return }

        Write-Host ''
        Write-Host "준비 끝. 주소: $ip" -ForegroundColor Green
        Write-Host '이 창과 LM Studio를 아침까지 닫지 마세요. 모니터는 꺼도 됩니다. 실험이 끝나면 Ctrl+C를 누르세요.' -ForegroundColor Yellow
        while ($true) { Start-Sleep 60 }
    }
    finally {
        [void]$power::SetThreadExecutionState([uint32]2147483648)
        if (Test-Path $lms) { & $lms server stop 2>$null }
        Remove-NetFirewallRule -Name $rule -ErrorAction SilentlyContinue
    }
}

Start-PrismServer
