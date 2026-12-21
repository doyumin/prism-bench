# Windows PC에서 Prism 모델 서버 준비하기

Radeon RX 9060 XT 16GB가 있는 Windows PC에서 모델을 돌리고, Mac mini에서 Tailscale을 통해 실험을 실행합니다. 메뉴 이름은 앱이나 Windows 버전, 표시 언어에 따라 조금 다를 수 있습니다.

1. **앱을 설치합니다.** Windows용 LM Studio를 설치하고 한 번 실행합니다. Windows에도 Tailscale을 설치하고 Mac mini에서 쓰는 것과 같은 계정으로 로그인합니다. 두 기기에서 Tailscale이 연결되면 Windows PowerShell에서 `tailscale ip -4`로 Windows의 Tailscale IPv4 주소를 확인합니다. [LM Studio 다운로드](https://lmstudio.ai/download) · [Tailscale 설치](https://tailscale.com/docs/install/windows)
2. **GPU 런타임을 고릅니다.** LM Studio에서 `Ctrl+Shift+R`로 런타임 메뉴를 엽니다. AMD GPU용 **Vulkan llama.cpp** 또는 앱에서 지원할 경우 **ROCm llama.cpp**를 설치하고 GGUF에 사용할 런타임으로 선택합니다. 최신 런타임을 사용합니다. [LM Studio 런타임](https://lmstudio.ai/blog/lmstudio-v0.3.9)
3. **모델 네 개를 받습니다.** Windows PowerShell에서 다음 명령을 실행합니다. `lms`를 찾을 수 없으면 `& "$env:USERPROFILE\.lmstudio\bin\lms.exe" bootstrap`을 실행한 뒤 PowerShell을 새로 엽니다. 목록의 저장소에서 각각 **Q4_K_M**만 받습니다. Swallow는 `rinrin0413` 버전을 사용합니다. [CLI 설치](https://lmstudio.ai/blog/lms) · [다운로드 옵션](https://lmstudio.ai/docs/cli/local-models/get) · [URL로 받기](https://lmstudio.ai/blog/lmstudio-v0.3.5)

   ```powershell
   lms get --gguf -y "https://huggingface.co/Qwen/Qwen3-8B-GGUF@q4_k_m"
   lms get --gguf -y "https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-7.8B-GGUF@q4_k_m"
   lms get --gguf -y "https://huggingface.co/rinrin0413/Qwen3-Swallow-8B-RL-v0.2-Q4_K_M-GGUF@q4_k_m"
   lms get --gguf -y "https://huggingface.co/lmstudio-community/Olmo-3-7B-Think-GGUF@q4_k_m"
   ```
4. **한 번에 모델 하나만 올립니다.** `lms ls`에서 모델 키를 확인합니다. 아래는 Qwen3 예시입니다. 바꿀 때는 Windows에서 `lms unload --all`을 먼저 실행하고, 다음 모델 키로 같은 설정을 적용합니다. `--parallel`이 인식되지 않으면 `lms load --help`로 설치 버전의 옵션을 확인하고, 앱의 모델 불러오기 화면에서 고급 설정을 열어 **Max Concurrent Predictions**를 4로 지정합니다. 이때 **Context Length**는 16384, GPU 오프로딩은 최대로 설정합니다. [모델 불러오기](https://lmstudio.ai/docs/cli/local-models/load) · [동시 요청 설정](https://lmstudio.ai/docs/app/advanced/parallel-requests)

   ```powershell
   lms load qwen3-8b -c 16384 --parallel 4 --gpu max
   lms ps
   ```
5. **접속 범위를 좁힌 뒤 서버를 켭니다.** 신뢰하는 Tailscale 네트워크에서만 사용하세요. 공유기에서 포트 포워딩은 절대 설정하지 마세요. Windows 방화벽에서 LM Studio나 TCP 1234를 모든 주소에 열어 둔 인바운드 허용 규칙이 있다면 비활성화합니다. 관리자 PowerShell에서 아래 규칙을 추가합니다. 원격 주소를 Mac mini의 Tailscale IPv4 주소 하나로 지정하면 범위를 더 좁힐 수 있습니다. [Windows 방화벽 규칙](https://learn.microsoft.com/powershell/module/netsecurity/new-netfirewallrule) · [Tailscale 주소 범위](https://tailscale.com/docs/reference/reserved-ip-addresses)

   ```powershell
   New-NetFirewallRule -Name Prism-LMStudio-Tailscale -DisplayName "Prism LM Studio (Tailscale)" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 1234 -RemoteAddress 100.64.0.0/10
   ```

   일반 PowerShell에서 `lms server start --port 1234 --bind <tailscale-ip>`를 실행합니다. `<tailscale-ip>`는 1단계에서 확인한 **Windows**의 주소로 바꿉니다. 앱에서 설정할 때는 **Developer**의 서버 설정에서 **Serve on Local Network**를 켜고 시작합니다. 앱으로 시작하면 다른 네트워크 주소에도 연결을 받을 수 있으므로 방화벽 범위를 먼저 확인하세요. 자동으로 모델을 올리는 **Just-In-Time Model Loading**은 꺼 둡니다. [네트워크 서버 설정](https://lmstudio.ai/docs/developer/core/server/serve-on-network) · [서버 CLI](https://lmstudio.ai/docs/cli/serve/server-start)
6. **절전을 끄고 접속을 확인합니다.** Windows의 **설정 → 시스템 → 전원 및 배터리 → 화면 및 절전**에서 전원 연결 시 절전 시간을 실험 동안 **안 함**으로 바꿉니다. Windows에서 `lms ps`로 모델 하나가 올라갔는지 확인합니다. Mac mini의 브라우저에서 `http://<tailscale-ip>:1234/v1/models`를 열어 모델 목록이 나오는지 확인합니다. 실험에서도 같은 Windows 주소의 `http://<tailscale-ip>:1234/v1`을 사용합니다.
7. **실험이 끝나면 원래대로 돌립니다.** Windows에서 `lms server stop`과 `lms unload --all`을 실행합니다. 앱에서 켰다면 **Serve on Local Network**도 끕니다. 관리자 PowerShell에서 `Remove-NetFirewallRule -Name Prism-LMStudio-Tailscale`로 추가한 규칙을 지웁니다. 절전 설정을 원래대로 돌리고, Tailscale을 더 쓰지 않는다면 Windows에서 연결을 끊습니다. [서버 중지와 모델 내리기](https://lmstudio.ai/docs/cli)
