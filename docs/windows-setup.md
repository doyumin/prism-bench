# Windows PC를 부 실험용 모델 서버로 쓰기

Radeon RX 9060 XT 16GB가 있는 Windows PC가 모델을 돌리고, Mac mini가 Tailscale로 문제를 보내 답변을 저장합니다.

1. 시작 버튼을 우클릭해 **터미널(관리자)** 를 엽니다.
2. 아래 한 줄을 붙여 넣습니다. 중간에 멈추면 같은 줄을 다시 실행합니다. 끝난 단계는 건너뜁니다.

   ```powershell
   irm https://raw.githubusercontent.com/doyumin/prism-bench/main/scripts/windows-setup.ps1 | iex
   ```
3. 브라우저가 열리면 Mac mini와 같은 계정으로 Tailscale에 로그인합니다. LM Studio 첫 화면의 안내는 넘깁니다.
4. "준비 끝"이 나오면 창과 LM Studio를 켠 채로 둡니다. 모델을 올리고 내리는 일은 Mac mini에서 합니다.
5. 실험이 끝나면 그 창에서 `Ctrl+C`를 누릅니다. 서버와 방화벽 규칙, 절전 방지가 함께 해제됩니다.

[스크립트](../scripts/windows-setup.ps1)가 하는 일: Tailscale과 LM Studio 설치, 모델 4개(약 19GB) 받기와 SHA-256 확인,
EXAONE 템플릿 설정 추가(시작 토큰 `[BOS]`가 빠지는 문제), Tailscale 주소에만 서버 열기.
공유기 포트 포워딩은 하지 않습니다. 남는 것은 앱 두 개, 모델, EXAONE 설정 파일입니다.
