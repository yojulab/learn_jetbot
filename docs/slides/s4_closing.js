(function () {
  const { h } = DECK;
  const { title, card, abbr, codeLinkPill, diagramCard } = UI;

  DECK.slide({
    id: 'closing-decision-matrix',
    part: 'closing',
    chap: '최종 의사결정 매트릭스',
    theme: 'white',
    title: '운영 상황별 최적화·경량화·서빙 기법 선택 매트릭스',
    notes: '병목 증상(학습 느림, VRAM 부족, 모델 용량 초과, 응답 지연, 재현 불가)에 따라 어떤 챕터의 기법을 먼저 적용해야 하는지 정리한 실전 치트시트입니다.',
    build(el, A) {
      const T = title(el, 'CLOSING · CHEATSHEET', '상황별 <span class="hb">최적화·서빙 기법</span> 의사결정 매트릭스', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 640, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="상황별 최적화 기법 선택 매트릭스">
        <table class="tbl tbl-sm">
          <thead>
            <tr>
              <th scope="col" style="width:270px">현장 증상 / 병목</th>
              <th scope="col" style="width:250px">1순위 권장 기법</th>
              <th scope="col">핵심 확인 지표 &amp; 주의사항</th>
              <th scope="col" style="width:150px">해당 챕터</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">실험 결과 재현이 안 됨</th><td><code>set_seed()</code> + MLflow SQLite</td><td>Git 커밋 해시 · 라이브러리 버전 · 아티팩트 경로 동시 기록</td><td><a class="code-link-pill py" href="#ch01-concept">Ch.01</a></td></tr>
            <tr><th scope="row">손실이 진동하거나 과적합</th><td>AdamW + Warmup Cosine + BN/Dropout</td><td>Train/Val 손실 갭 확인 후 Optuna TPE 탐색 적용</td><td><a class="code-link-pill py" href="#ch02-concept">Ch.02</a></td></tr>
            <tr><th scope="row">GPU VRAM OOM · 학습 느림</th><td>AMP(FP16/BF16) + Grad Accum + Profiler</td><td>병목 구간 먼저 측정 후 DDP / <code>torch.compile</code> 적용</td><td><a class="code-link-pill py" href="#ch03-concept">Ch.03</a></td></tr>
            <tr><th scope="row">엣지/CPU 배포 용량 초과</th><td>INT8 PTQ 또는 Pruning + Recovery FT</td><td>ARM64(<code>qnnpack</code>) / x86(<code>fbgemm</code>) 엔진 호환성 체크</td><td><a class="code-link-pill py" href="#ch04-concept">Ch.04</a></td></tr>
            <tr><th scope="row">PyTorch 추론 지연시간 초과</th><td>ONNX Export + ONNX Runtime(EP 자동)</td><td><code>np.allclose()</code> 수치 오차 검증 후 p50/p95/FPS 비교</td><td><a class="code-link-pill py" href="#ch05-concept">Ch.05</a></td></tr>
            <tr><th scope="row">실운영 품질 저하 · 트래픽 급증</th><td>FastAPI + 부하 테스트 + 드리프트 로깅</td><td><code>X-Inference-Ms</code> 헤더, 저신뢰도 샘플 JSONL 수집·알림</td><td><a class="code-link-pill py" href="#ch06-concept">Ch.06</a></td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">핵심 원칙</span><span>항상 <b>① 계측 → ② 단일 기법 적용 → ③ Before/After 정량 비교</b> 순서로 진행해야 회귀(Regression)를 막을 수 있습니다.</span>`);
      A(kc, 'up', 0.22, { dur: 0.4 });
      abbr(el, [['EP', 'Execution Provider'], ['JSONL', 'JSON Lines'], ['TPE', 'Tree-structured Parzen Estimator']]);
    },
  });

  DECK.slide({
    id: 'closing-next-steps',
    part: 'closing',
    chap: '전체 커리큘럼 로드맵',
    theme: 'night',
    dots: true,
    title: '다음 학습 로드맵: 4개 전문 과정 연결 지도',
    notes: '이 과정(딥러닝 최적화·경량화 & MLOps 서빙)을 마친 뒤 이어지는 데이터 전처리·비전·생성형 AI 실전 과정을 연결해 보여줍니다.',
    build(el, A) {
      const T = title(el, 'CLOSING · NEXT STEPS', '학습 여정의 다음 단계: <span class="hl">4개 실전 과정 로드맵</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 204, w: 1720, h: 270, pad: 22,
        title: 'AI 엔지니어링 실전 커리큘럼 연결 흐름',
        svg: UI.chainSvg([
          { badge: 'FOUNDATION', title: '이미지 전처리 & CV 기초', sub: 'OpenCV · NumPy · 증강', tone: 'blue' },
          { badge: 'MODELING', title: '컴퓨터 비전 딥러닝', sub: '분류 · 탐지 · 세그멘테이션', tone: 'amber' },
          { badge: 'CURRENT', title: '최적화·경량화 & MLOps', sub: 'AMP · PTQ · ONNX · FastAPI', tone: 'green' },
          { badge: 'SCALE-UP', title: 'LLM · 멀티모달 서빙', sub: '양자화 추론 · 운영 관측', tone: 'violet' },
        ], { dark: true, boxH: 118, gap: 56 }),
        boxH: 192,
      });
      A(diag, 'up', 0.1, { dur: 0.42 });

      const c = card(el, { x: 100, y: 500, w: 1720, h: 330, pad: 28 });
      c.innerHTML = `
        <div class="row" style="justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:18px">
          <div class="h4">저장소 핵심 문서 &amp; 빠른 검증 명령 다시 보기</div>
          <div class="link-group">
            ${codeLinkPill('doc', 'GitHub 저장소', 'README.md')}
            ${codeLinkPill('doc', '전체 교안 허브', 'docs/README.md')}
            ${codeLinkPill('doc', 'Docker 서빙 가이드', 'dockers/README.md')}
            ${codeLinkPill('doc', 'Chapters README', 'chapters/README.md')}
          </div>
        </div>
        <div class="mini-card-grid" style="grid-template-columns:repeat(3,1fr)">
          <div class="mini-card"><strong>1. 코드 품질 점검</strong><span><code>ruff check .</code><br>PEP 8 및 정적 오류 즉시 검증</span></div>
          <div class="mini-card"><strong>2. 전 챕터 통합 검증</strong><span><code>pytest -v</code><br>FastAPI TestClient · CPU 폴백 스모크</span></div>
          <div class="mini-card"><strong>3. 서빙 컨테이너 기동</strong><span><code>docker compose -f dockers/docker-compose.serving.yml up --build</code></span></div>
        </div>`;
      A(c, 'up', 0.2, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">완료!</span><span>수고하셨습니다! 모든 슬라이드와 시각화 대시보드는 언제든 <a href="index.html" style="color:#4BE3A6;font-weight:800">홈 포털</a>에서 다시 열 수 있습니다.</span>`);
      A(kc, 'up', 0.3, { dur: 0.4 });
    },
  });
})();
