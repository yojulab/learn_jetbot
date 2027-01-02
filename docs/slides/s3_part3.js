(function () {
  const { h } = DECK;
  const { title, card, abbr, partDividerSlide, diagramCard, vizLayout, codeNavSlide } = UI;

  /* Part 3 Intro */
  DECK.slide({
    id: 'p3-intro',
    part: 'p3',
    chap: 'Part 3 시작',
    theme: 'night',
    dots: true,
    title: 'Part 3. ONNX 추론 가속 & FastAPI·Docker MLOps 서빙 (Ch.05~06)',
    notes: 'Part 3에서는 경량화된 PyTorch 모델을 프레임워크 독립적인 ONNX 포맷으로 변환·검증하고, FastAPI + Docker 서버와 부하 테스트·드리프트 로깅까지 운영 루프를 완성합니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 3 · CHAPTERS 05–06',
        heading: 'ONNX 추론 가속 &amp; <span class="hl">FastAPI·Docker 서빙</span>',
        diagramTitle: 'Part 3 추론 가속 & 운영 서빙 흐름',
        badge: '9 Slides',
        badgeBg: 'rgba(124,92,255,.22)',
        badgeFg: '#DDD6FE',
        steps: [
          { badge: 'CH05-1', title: 'ONNX Export', sub: 'opset=17 · dynamic', tone: 'violet' },
          { badge: 'CH05-2', title: '수치 정합성 검증', sub: 'onnx.checker · allclose', tone: 'blue' },
          { badge: 'CH05-3', title: 'ORT 벤치마크', sub: 'p50/p95/FPS/RSS', tone: 'amber' },
          { badge: 'CH06-1', title: 'FastAPI 추론 API', sub: '/health · /predict', tone: 'teal' },
          { badge: 'CH06-2', title: '부하 테스트', sub: 'p50/p95/p99/RPS', tone: 'blue' },
          { badge: 'CH06-3', title: '드리프트 수집 루프', sub: 'drift_samples.jsonl', tone: 'green' },
        ],
        rows: [
          ['Ch.05', 'ONNX 추론 가속·벤치마킹', 'ONNX 변환, 수치 검증, ORT EP 자동 탐색, 통합 지표 리포트', 'chapters/ch05_onnx_trt_benchmark'],
          ['Ch.06', 'FastAPI·Docker 모델 서빙', 'ONNX Runtime FastAPI 서버, 부하 테스트, 드리프트 감지 미들웨어', 'chapters/ch06_fastapi_docker_serving'],
        ],
        highlights: [
          ['이식성 확보', 'PyTorch → ONNX(CUDA/TRT/OpenVINO/CPU)'],
          ['운영 관측성', '응답 헤더 X-Inference-Ms & 드리프트 로그'],
        ],
        callout: '<b>변환은 끝이 아니라 시작입니다.</b> 수치 검증(allclose)과 부하 테스트(p99), 드리프트 로그까지 갖춰야 운영 서빙이 완성됩니다.',
        abbr: [['ONNX', 'Open Neural Network Exchange'], ['TRT', 'TensorRT'], ['RPS', 'Requests Per Second']],
      });
    },
  });

  /* Ch.05 Concept */
  DECK.slide({
    id: 'ch05-concept',
    part: 'p3',
    chap: 'Ch.05 · 개념',
    theme: 'paper',
    title: 'Ch.05 ONNX 변환·수치 검증·추론 런타임 가속 파이프라인',
    notes: 'PyTorch 모델을 ONNX로 내보낸 뒤에는 반드시 구조 검증(onnx.checker)과 출력 수치 비교(np.allclose)를 거쳐야 실서비스 오답을 막을 수 있습니다.',
    build(el, A) {
      const T = title(el, 'CH.05 · ONNX & INFERENCE ACCELERATION', '안전한 <span class="hb">ONNX 변환·검증·ORT 가속</span> 4단계', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const top = diagramCard(el, {
        x: 100, y: 196, w: 1720, h: 256, pad: 18,
        title: 'PyTorch 모델 → ONNX Runtime 검증 및 리포팅 흐름',
        svg: UI.chainSvg([
          { badge: 'EXPORT', title: 'ONNX Export', sub: 'opset=17 · dynamic batch', tone: 'violet' },
          { badge: 'CHECK', title: '수치 정합성 검증', sub: 'onnx.checker + allclose', tone: 'blue' },
          { badge: 'RUN', title: 'ONNX Runtime 실행', sub: 'CUDA / TRT / CPU EP', tone: 'amber' },
          { badge: 'REPORT', title: '통합 벤치마크', sub: 'Macro-F1 · p50 · p95 · FPS', tone: 'green' },
        ], { boxH: 112, gap: 58 }),
        boxH: 178,
      });
      A(top, 'up', 0.08, { dur: 0.4 });

      const bot = card(el, { x: 100, y: 472, w: 1720, h: 420, pad: 24 });
      bot.innerHTML = `<div class="h4" style="margin-bottom:12px">ONNX 변환·검증 시 꼭 확인해야 할 4가지 핵심 지표</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="Ch.05 ONNX 검증 핵심 지표 표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col" style="width:230px">검증 항목</th><th scope="col">사용 도구 / 기준</th><th scope="col">실패 시 위험 요소</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">그래프 구조 검사</th><td><code>onnx.checker.check_model()</code></td><td>PyTorch 종속·opset 오류 차단 (커스텀 연산자 주의)</td></tr>
              <tr><th scope="row">동적 배치 지원</th><td><code>dynamic_axes={"input": {0: "batch"}}</code></td><td>배치 1 고정 한계 해결 → 실시간 배치 추론 가능</td></tr>
              <tr><th scope="row">수치 정합성 오차</th><td><code>max_abs_diff</code> · <code>np.allclose()</code></td><td>Silent Accuracy Drop 방지 (임계 오차 검증)</td></tr>
              <tr><th scope="row">속도·품질 통합 지표</th><td>Macro-F1, mAP, p50/p95 ms, FPS, RSS</td><td>평균 지연 착시 극복 (네트워크 지연은 Ch.06 측정)</td></tr>
            </tbody>
          </table>
        </div>`;
      A(bot, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['ORT', 'ONNX Runtime'], ['EP', 'Execution Provider'], ['mAP', 'mean Average Precision']]);
    },
  });

  /* Ch.05 Table */
  DECK.slide({
    id: 'ch05-table',
    part: 'p3',
    chap: 'Ch.05 · 비교표',
    theme: 'white',
    title: 'Ch.05 추론 런타임 Execution Provider 비교 (ORT / TensorRT / OpenVINO)',
    notes: '동일한 ONNX 모델 하나로 서버 GPU(CUDA/TensorRT)부터 인텔 CPU/iGPU(OpenVINO), 범용 CPU까지 교체해 실행할 수 있습니다.',
    build(el, A) {
      const T = title(el, 'CH.05 · EXECUTION PROVIDERS', '<span class="hl">추론 백엔드(EP)</span> 특성 &amp; 폴백 전략 비교', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 202, w: 1720, h: 560, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="추론 런타임 백엔드 비교표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:240px">실행 백엔드 (EP)</th><th scope="col" style="width:210px">대상 하드웨어</th><th scope="col">특징 &amp; 장점</th><th scope="col" style="width:280px">미설치 시 폴백</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">TensorRT EP</th><td>NVIDIA GPU</td><td>커널 융합으로 PyTorch 지연 극복 (단, 빌드 시간↑)</td><td>CUDA EP → CPU EP</td></tr>
            <tr><th scope="row">CUDA EP</th><td>NVIDIA GPU</td><td>범용 GPU 가속·빌드 짧음 (드라이버 버전 의존)</td><td>CPU EP 자동 폴백</td></tr>
            <tr><th scope="row">OpenVINO EP</th><td>Intel CPU / iGPU</td><td>인텔 벡터 명령 최적화 (타 벤더 효과 제한)</td><td>CPU EP 자동 폴백</td></tr>
            <tr><th scope="row">CPU EP (ORT_ENABLE_ALL)</th><td>모든 x86 / ARM</td><td>추가 드라이버 불필요 (세션 재생성 금지)</td><td>기본 안전 실행</td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">권장</span><span>추론 벤치마크는 항상 <b>p50(평균 체감)</b>과 <b>p95(느린 5% 꼬리 지연)</b>를 함께 봐야 실서비스 SLA를 정확히 판단할 수 있습니다.</span>`);
      A(kc, 'up', 0.22, { dur: 0.4 });
      abbr(el, [['SLA', 'Service Level Agreement'], ['RSS', 'Resident Set Size']]);
    },
  });

  /* Ch.05 Viz */
  DECK.slide({
    id: 'ch05-viz',
    part: 'p3',
    chap: 'Ch.05 · 시각화',
    theme: 'paper',
    title: 'Ch.05 시각화 대시보드: ONNX Export & 추론 벤치마크 흐름',
    notes: '다크 테마 대시보드에서 ONNX 변환부터 통합 벤치마크 리포트까지의 흐름과 핵심 지표를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'CH.05 · VISUAL DASHBOARD',
        heading: 'ONNX 변환 &amp; <span class="hb">ORT 벤치마크</span> 대시보드',
        href: 'viz/ch05_onnx_trt_benchmark.html',
        iframeTitle: 'Ch.05 ONNX 변환 및 추론 벤치마크 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>1. 호환 추출:</b> <code>opset=17</code>과 <code>dynamo=False</code> 옵션으로 안정적인 ONNX 그래프를 생성합니다.',
          '<b>2. 자동 폴백 탐색:</b> TensorRT/CUDA/OpenVINO가 없는 PC에서도 자동으로 CPU EP로 벤치마크합니다.',
          '<b>3. 통합 리포트:</b> 속도뿐 아니라 Macro-F1·mAP·모델 용량을 JSON+Markdown으로 함께 저장합니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: 'ONNX Runtime 세션 생성은 비용이 크므로, 추론 요청마다 새로 만들지 말고 서버 시작 시 1회만 생성해 재사용하세요.',
        links: [
          ['l2', 'inference_benchmark_suite.py', 'chapters/ch05_onnx_trt_benchmark/L2_practice/inference_benchmark_suite.py'],
          ['doc', 'Ch.05 교안', 'docs/ch05_onnx_trt_benchmark.md'],
        ],
        abbr: [['ONNX', 'Open Neural Network Exchange'], ['F1', 'F1 Score (Macro Average)']],
      });
    },
  });

  /* Ch.05 Code Links */
  DECK.slide({
    id: 'ch05-code',
    part: 'p3',
    chap: 'Ch.05 · GitHub 링크',
    theme: 'white',
    title: 'Ch.05 실습 코드 & 노트북 바로가기',
    notes: 'L1 ONNX Export/ORT 노트북 2종과 L2 벤치마크 스위트·통합 리포터 스크립트 링크입니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'CH.05 · CODE & NOTEBOOKS',
        heading: 'Ch.05 <span class="hb">ONNX·벤치마크</span> GitHub 링크 허브',
        docPath: 'docs/ch05_onnx_trt_benchmark.md',
        readmePath: 'chapters/ch05_onnx_trt_benchmark/README.md',
        vizHref: 'viz/ch05_onnx_trt_benchmark.html',
        flowSteps: [
          { badge: 'L1-01', title: 'ONNX Export', sub: 'checker · allclose', tone: 'violet' },
          { badge: 'L1-02', title: 'ORT 추론 실행', sub: 'EP 자동 탐색', tone: 'blue' },
          { badge: 'L2-01', title: '벤치마크 스위트', sub: 'p50/p95/FPS/RSS', tone: 'amber' },
          { badge: 'L2-02', title: '통합 리포터', sub: 'JSON + Markdown', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_export_to_onnx', desc: 'dynamic batch Export, onnx.checker, 배치별 np.allclose 검증', output: 'model.onnx / diff 로그', links: [['ipynb', '.ipynb', 'chapters/ch05_onnx_trt_benchmark/L1_intro/01_export_to_onnx.ipynb'], ['py', '.py', 'chapters/ch05_onnx_trt_benchmark/L1_intro/01_export_to_onnx.py']] },
          { level: 'L1_intro', title: '02_onnxruntime_infer', desc: 'ORT_ENABLE_ALL 최적화 및 CUDA/CPU EP 자동 탐색 추론', output: 'ORT 추론 결과', links: [['ipynb', '.ipynb', 'chapters/ch05_onnx_trt_benchmark/L1_intro/02_onnxruntime_infer.ipynb'], ['py', '.py', 'chapters/ch05_onnx_trt_benchmark/L1_intro/02_onnxruntime_infer.py']] },
          { level: 'L2_practice', title: 'inference_benchmark_suite.py', desc: 'PyTorch vs ORT 지연시간(p50/p95)·FPS·RSS 메모리 정량 비교', output: 'benchmark.json / .md', links: [['l2', '.py', 'chapters/ch05_onnx_trt_benchmark/L2_practice/inference_benchmark_suite.py']] },
          { level: 'L2_practice', title: 'unified_metrics_reporter.py', desc: 'Macro-F1, mAP, 지연시간, 모델 크기를 단일 리포트로 병합', output: 'unified_report.md', links: [['l2', '.py', 'chapters/ch05_onnx_trt_benchmark/L2_practice/unified_metrics_reporter.py']] },
        ],
      });
    },
  });

  /* Ch.06 Concept */
  DECK.slide({
    id: 'ch06-concept',
    part: 'p3',
    chap: 'Ch.06 · 개념',
    theme: 'paper',
    title: 'Ch.06 FastAPI · Docker 모델 서빙 & 드리프트 모니터링 루프',
    notes: '추론 API 엔드포인트(/health, /predict)를 만들고, 응답시간 헤더 측정·부하 테스트·저신뢰도 드리프트 샘플 수집까지 연결해 MLOps 운영 루프를 닫습니다.',
    build(el, A) {
      const T = title(el, 'CH.06 · FASTAPI & DOCKER SERVING', '운영 가능한 <span class="hb">FastAPI 추론 서버 &amp; 드리프트 감시</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const top = diagramCard(el, {
        x: 100, y: 196, w: 1720, h: 256, pad: 18,
        title: '클라이언트 요청에서 드리프트 샘플 수집까지의 서빙 흐름',
        svg: UI.chainSvg([
          { badge: 'CLIENT', title: '요청 · 부하 테스트', sub: 'JSON / HTTP', tone: 'slate' },
          { badge: 'API', title: 'FastAPI /predict', sub: 'Pydantic 검증', tone: 'blue' },
          { badge: 'ENGINE', title: 'ONNX Runtime', sub: 'X-Inference-Ms 헤더', tone: 'violet' },
          { badge: 'MONITOR', title: '드리프트 수집 루프', sub: 'drift_samples.jsonl', tone: 'green' },
        ], { boxH: 112, gap: 58 }),
        boxH: 178,
      });
      A(top, 'up', 0.08, { dur: 0.4 });

      const bot = card(el, { x: 100, y: 472, w: 1720, h: 420, pad: 24 });
      bot.innerHTML = `<div class="h4" style="margin-bottom:12px">단계별 FastAPI 서빙 API 계약 요약</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="Ch.06 FastAPI 엔드포인트 계약 표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col" style="width:270px">스크립트</th><th scope="col" style="width:180px">엔드포인트</th><th scope="col">요청 JSON</th><th scope="col">핵심 응답 / 헤더</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">01_fastapi_hello_infer</th><td><code>/health</code>, <code>/predict</code></td><td><code>{"values": [float, ...]}</code></td><td><code>predicted_class</code>, <code>probabilities</code></td></tr>
              <tr><th scope="row">onnx_fastapi_server.py</th><td><code>/health</code>, <code>/predict</code></td><td><code>{"features": [3072]}</code></td><td><code>predicted_class</code> + <code>X-Inference-Ms</code></td></tr>
              <tr><th scope="row">load_test_client.py</th><td>ASGI / HTTP</td><td><code>{"features": [3072]}</code></td><td><code>p50_ms</code>, <code>p95_ms</code>, <code>p99_ms</code>, <code>rps</code></td></tr>
              <tr><th scope="row">drift_alert_middleware.py</th><td><code>/health</code>, <code>/predict</code></td><td><code>{"features": [3072]}</code></td><td><code>confidence</code>, <code>drift_flagged</code>, JSONL 저장</td></tr>
            </tbody>
          </table>
        </div>`;
      A(bot, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['REST', 'Representational State Transfer'], ['ASGI', 'Asynchronous Server Gateway Interface'], ['JSONL', 'JSON Lines']]);
    },
  });

  /* Ch.06 Table */
  DECK.slide({
    id: 'ch06-table',
    part: 'p3',
    chap: 'Ch.06 · 체크리스트',
    theme: 'white',
    title: 'Ch.06 운영 배포 전 체크리스트 & Docker 서빙 전략',
    notes: '모델을 Docker 컨테이너에 담아 배포할 때 확인해야 할 헬스체크·입력 검증·성능 부하·모니터링 4대 체크리스트입니다.',
    build(el, A) {
      const T = title(el, 'CH.06 · PRODUCTION CHECKLIST', 'Docker 배포 전 <span class="hl">운영 서빙 4대 체크리스트</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 202, w: 1720, h: 560, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="운영 서빙 4대 체크리스트 표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:220px">점검 영역</th><th scope="col" style="width:260px">핵심 구현</th><th scope="col">검증 방법 (DoD)</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">헬스체크</th><td><code>GET /health</code></td><td>무중단 준비 상태 200 확인 (한계: 모델 성능 저하 미감지)</td></tr>
            <tr><th scope="row">입력 스키마 검증</th><td>Pydantic 타입·길이 검사</td><td>500 장애 대신 422 명확 반환 (한계: 분포 이상 미탐)</td></tr>
            <tr><th scope="row">지연시간 · 부하</th><td><code>X-Inference-Ms</code> + 부하 테스트</td><td>p50/p95/p99·RPS 확인 (ASGI는 TCP 지연 제외)</td></tr>
            <tr><th scope="row">드리프트 감시</th><td>저신뢰도 <code>JSONL</code> 로깅</td><td>조용한 오판 포착 (확장: 알림·자동 재학습 연결 필요)</td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">실행</span><span><code>docker compose -f dockers/docker-compose.serving.yml up --build</code> 한 줄로 FastAPI ONNX 서빙 컨테이너를 단독 기동합니다.</span>`);
      A(kc, 'up', 0.22, { dur: 0.4 });
      abbr(el, [['DoD', 'Definition of Done'], ['HTTP', 'Hypertext Transfer Protocol']]);
    },
  });

  /* Ch.06 Viz */
  DECK.slide({
    id: 'ch06-viz',
    part: 'p3',
    chap: 'Ch.06 · 시각화',
    theme: 'paper',
    title: 'Ch.06 시각화 대시보드: FastAPI 서빙 & 드리프트 모니터링',
    notes: '다크 테마 대시보드에서 API 서빙 아키텍처, 부하 테스트 지표, 드리프트 수집 루프를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'CH.06 · VISUAL DASHBOARD',
        heading: 'FastAPI 서빙 &amp; <span class="hb">드리프트 감시</span> 대시보드',
        href: 'viz/ch06_fastapi_docker_serving.html',
        iframeTitle: 'Ch.06 FastAPI 및 Docker 서빙 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>1. TestClient 검증:</b> Docker를 띄우기 전에도 <code>pytest</code>로 API 계약을 1초 안에 검증합니다.',
          '<b>2. 헤더 계측:</b> <code>X-Inference-Ms</code> 응답 헤더로 네트워크 지연과 순수 모델 추론 시간을 분리합니다.',
          '<b>3. 폐루프 MLOps:</b> 저신뢰도 샘플을 JSONL로 모아 다음 학습 데이터 개선으로 되돌립니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: '서빙 컨테이너 이미지 크기를 줄이려면 학습용 PyTorch 대신 경량 ONNX Runtime CPU/GPU 베이스 이미지를 우선 고려하세요.',
        links: [
          ['l2', 'onnx_fastapi_server.py', 'chapters/ch06_fastapi_docker_serving/L2_practice/onnx_fastapi_server.py'],
          ['doc', 'Ch.06 교안', 'docs/ch06_fastapi_docker_serving.md'],
        ],
        abbr: [['API', 'Application Programming Interface'], ['MLOps', 'Machine Learning Operations']],
      });
    },
  });

  /* Ch.06 Code Links */
  DECK.slide({
    id: 'ch06-code',
    part: 'p3',
    chap: 'Ch.06 · GitHub 링크',
    theme: 'white',
    title: 'Ch.06 실습 코드 & 노트북 바로가기',
    notes: 'L1 FastAPI 입문, L2 ONNX 서버·부하 테스트 클라이언트, L3 드리프트 감지 미들웨어 링크입니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'CH.06 · CODE & NOTEBOOKS',
        heading: 'Ch.06 <span class="hb">FastAPI·Docker 서빙</span> GitHub 링크 허브',
        docPath: 'docs/ch06_fastapi_docker_serving.md',
        readmePath: 'chapters/ch06_fastapi_docker_serving/README.md',
        vizHref: 'viz/ch06_fastapi_docker_serving.html',
        flowSteps: [
          { badge: 'L1-01', title: 'FastAPI 입문', sub: '/health · /predict', tone: 'blue' },
          { badge: 'L2-01', title: 'ONNX 서버', sub: 'X-Inference-Ms', tone: 'violet' },
          { badge: 'L2-02', title: '부하 테스트', sub: 'p50/p95/p99/RPS', tone: 'amber' },
          { badge: 'L3', title: '드리프트 미들웨어', sub: 'JSONL 수집', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_fastapi_hello_infer', desc: '최소 FastAPI /health 및 /predict 추론 API와 Pydantic 스키마', output: 'predicted_class JSON', links: [['ipynb', '.ipynb', 'chapters/ch06_fastapi_docker_serving/L1_intro/01_fastapi_hello_infer.ipynb'], ['py', '.py', 'chapters/ch06_fastapi_docker_serving/L1_intro/01_fastapi_hello_infer.py']] },
          { level: 'L2_practice', title: 'onnx_fastapi_server.py', desc: 'ONNX Runtime 세션 기반 추론 서버 및 X-Inference-Ms 헤더 계측', output: 'ONNX API 서버', links: [['l2', '.py', 'chapters/ch06_fastapi_docker_serving/L2_practice/onnx_fastapi_server.py']] },
          { level: 'L2_practice', title: 'load_test_client.py', desc: 'ASGI/HTTP 비동기 부하 테스트로 p50/p95/p99/RPS 측정', output: '부하 테스트 요약표', links: [['l2', '.py', 'chapters/ch06_fastapi_docker_serving/L2_practice/load_test_client.py']] },
          { level: 'L3_advanced', title: 'drift_alert_middleware.py', desc: '낮은 신뢰도(confidence) 예측을 탐지해 JSONL로 자동 적재', output: 'drift_samples.jsonl', links: [['l3', '.py', 'chapters/ch06_fastapi_docker_serving/L3_advanced/drift_alert_middleware.py']] },
        ],
      });
    },
  });
})();
