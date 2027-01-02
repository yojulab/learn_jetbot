(function () {
  const { h } = DECK;
  const { title, card, chip, abbr, codeLinkPill, diagramCard } = UI;

  DECK.slide({
    id: 'cover',
    part: 'opening',
    chap: '과정 표지',
    theme: 'night',
    dots: true,
    noChrome: true,
    title: '딥러닝 최적화·경량화 & MLOps 서빙 (3 Parts · 6 Chapters)',
    notes: '메인 강의 웹 PPT 표지입니다. 좌우 방향키/Space로 이동하며 O키로 전체 목차를 열 수 있습니다. 연습문제와 긴 코드는 제외하고 GitHub 링크로 연결했습니다.',
    build(el, A) {
      const tag = h('div', 'row abs', el);
      tag.style.cssText = 'left:110px;top:92px;gap:12px;flex-wrap:wrap';
      chip(tag, '3 Parts · 6 Chapters (32 Slides)', { bg: 'rgba(75,227,166,.16)', fg: '#4BE3A6' });
      chip(tag, 'AMP · Pruning · Quantization · ONNX · FastAPI', { bg: 'rgba(47,107,255,.22)', fg: '#9DBBFF' });
      chip(tag, '초급자 맞춤 · 다이어그램 & 표 중심', { bg: 'rgba(124,92,255,.22)', fg: '#C7B8FF' });
      A(tag, 'fade', 0, { dur: 0.4 });

      const qrBox = h('div', 'row abs', el);
      qrBox.style.cssText = 'right:110px;top:170px;gap:18px';
      qrBox.innerHTML = `<a class="qr-slide-card" href="https://www.linkedin.com/in/oh-sanghun-5a5b11b9/" target="_blank" rel="noopener noreferrer">
          <img src="assets/qr_linkedin.svg" alt="LinkedIn QR 코드"><span>LinkedIn</span>
        </a>
        <a class="qr-slide-card" href="https://www.facebook.com/otter.oh" target="_blank" rel="noopener noreferrer">
          <img src="assets/qr_facebook.svg" alt="Facebook QR 코드"><span>Facebook</span>
        </a>`;
      A(qrBox, 'fade', 0.2, { dur: 0.42 });

      const hero = h('div', 'abs', el);
      hero.style.cssText = 'left:110px;top:215px;width:1280px';
      h('h1', 'h1', hero, '딥러닝 최적화·경량화 &amp; MLOps 서빙:<br><span class="hl">학습 가속에서 실전 API 운영까지</span>').style.cssText = 'font-size:56px;line-height:1.22';
      h('div', 'b1', hero, 'CPU 자동 폴백과 Before/After 정량 비교표로 배우는 <b>Part 1(환경·학습 최적화)</b> · <b>Part 2(GPU 가속·경량화)</b> · <b>Part 3(ONNX 가속·FastAPI 서빙)</b>').style.cssText = 'margin-top:26px;color:#AEB8D3;font-size:25px;line-height:1.58';
      A(hero, 'up', 0.12, { dur: 0.48 });

      const infoCard = card(el, { x: 110, y: 635, w: 1700, h: 270, pad: 28 });
      infoCard.innerHTML = `
        <div class="row" style="justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap">
          <div class="h4">빠른 시작 가이드 &amp; 저장소 핵심 링크</div>
          <div class="link-group">
            ${codeLinkPill('doc', '저장소 README', 'README.md')}
            ${codeLinkPill('doc', 'Docker 가이드', 'dockers/README.md')}
            ${codeLinkPill('py', '공통 설정 유틸', 'shared/config.py')}
            ${codeLinkPill('doc', '전체 교안 허브', 'docs/README.md')}
          </div>
        </div>
        <div class="mini-card-grid" style="grid-template-columns:repeat(3,1fr);margin-top:20px">
          <div class="mini-card"><strong>1. 연습문제 대신 직관 이해</strong><span>다이어그램과 비교표로 "언제, 왜 이 최적화 기법을 쓰는지" 파악합니다.</span></div>
          <div class="mini-card"><strong>2. 코드는 GitHub 링크로 열기</strong><span>각 챕터 마지막 장에서 <code>.ipynb</code> / <code>.py</code> 파일을 새 탭으로 바로 엽니다.</span></div>
          <div class="mini-card"><strong>3. 키보드 단축키</strong><span><code>→/Space</code> 다음 · <code>←</code> 이전 · <code>O</code> 전체 목차 · <code>P</code> 발표자 창</span></div>
        </div>`;
      A(infoCard, 'up', 0.25, { dur: 0.45 });

      abbr(el, [['AMP', 'Automatic Mixed Precision'], ['PTQ', 'Post-Training Quantization'], ['ONNX', 'Open Neural Network Exchange']], { noChrome: true });
    },
  });

  DECK.slide({
    id: 'e2e-architecture',
    part: 'opening',
    chap: '전체 파이프라인 지도',
    theme: 'white',
    title: '전체 아키텍처: 실험 코드가 운영 서빙 API가 되기까지 (3 Parts)',
    notes: '실험 재현 환경(Ch.01~02) → 학습 가속·경량화(Ch.03~04) → ONNX 가속·FastAPI 서빙(Ch.05~06) 흐름을 한 장으로 조망합니다.',
    build(el, A) {
      const T = title(el, 'SYSTEM OVERVIEW · END-TO-END PIPELINE', '학습 실험 코드가 <span class="hb">운영 서빙 API</span>가 되기까지 (3 Parts)', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 276, pad: 20,
        title: 'Part 1 → Part 2 → Part 3 최적화·서빙 변환 흐름',
        svg: UI.chainSvg([
          { badge: 'INPUT', title: '기준 학습 코드', sub: 'PyTorch FP32', tone: 'slate' },
          { badge: 'PART 1', title: '환경·MLflow·최적화', sub: 'Ch.01 ~ Ch.02', tone: 'blue' },
          { badge: 'PART 2', title: 'AMP·DDP·경량화', sub: 'Ch.03 ~ Ch.04', tone: 'amber' },
          { badge: 'PART 3', title: 'ONNX·FastAPI 서빙', sub: 'Ch.05 ~ Ch.06', tone: 'violet' },
          { badge: 'OUTPUT', title: '운영 추론 서비스', sub: 'Docker + 드리프트 감시', tone: 'green' },
        ], { boxH: 118, gap: 50 }),
        boxH: 196,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tblCard = card(el, { x: 100, y: 498, w: 1720, h: 402, pad: 24 });
      tblCard.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="파트별 입출력 변화 표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:170px">파트</th><th scope="col" style="width:220px">챕터</th><th scope="col">입력 상태</th><th scope="col">핵심 처리</th><th scope="col">출력 결과</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">Part 1</th><td>Ch.01 · Ch.02</td><td>하드코딩된 디바이스 · 불안정한 학습</td><td>CPU 자동 폴백 · MLflow SQLite · Optimizer/LR/Optuna</td><td>재현 가능하고 일반화된 최적 모델</td></tr>
            <tr><th scope="row">Part 2</th><td>Ch.03 · Ch.04</td><td>느린 FP32 학습 · 무거운 가중치</td><td>AMP · Grad Accum · Profiler · DDP · 프루닝/증류/PTQ</td><td>빠르고 가벼운 경량화 체크포인트</td></tr>
            <tr><th scope="row">Part 3</th><td>Ch.05 · Ch.06</td><td>PyTorch 의존 추론 · 수동 실행</td><td>ONNX Export/ORT 벤치마크 · FastAPI · 부하 테스트 · 드리프트</td><td>검증된 고속 추론 Docker API 서버</td></tr>
          </tbody>
        </table>
      </div>`;
      A(tblCard, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['DDP', 'Distributed Data Parallel'], ['ORT', 'ONNX Runtime'], ['HPO', 'Hyperparameter Optimization']]);
    },
  });

  DECK.slide({
    id: 'master-curriculum',
    part: 'opening',
    chap: '3 Parts · 6 Chapters 편성표',
    theme: 'paper',
    title: '3 Parts · 6 Chapters 마스터 편성표 & GitHub 바로가기',
    notes: '각 챕터의 슬라이드 위치, 시각화 대시보드, GitHub 교안/코드 폴더를 한 표로 제공합니다.',
    build(el, A) {
      const T = title(el, 'CURRICULUM MAP · 3 PARTS · 6 CHAPTERS', '한눈에 보는 <span class="hl">6개 챕터</span> 마스터 편성표', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 196, w: 1720, h: 700, pad: 22 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="6개 챕터 마스터 편성표">
        <table class="tbl tbl-sm">
          <thead>
            <tr>
              <th scope="col" style="width:120px">Part</th>
              <th scope="col" style="width:210px">챕터</th>
              <th scope="col">핵심 주제 (초급자 눈높이)</th>
              <th scope="col" style="width:140px">슬라이드</th>
              <th scope="col" style="width:130px">시각화</th>
              <th scope="col" style="width:250px">GitHub 교안 &amp; 코드</th>
            </tr>
          </thead>
          <tbody>
            <tr><th scope="row">Part 1</th><td><b>Ch.01</b> 환경·MLflow</td><td>CUDA/CPU 자동 폴백, 양자화 엔진 선택, SQLite MLflow</td><td><a class="code-link-pill py" href="#ch01-concept">이동 ↗</a></td><td><a class="code-link-pill viz" href="viz/ch01_env_mlflow_setup.html" target="_blank" rel="noopener noreferrer">🎨 viz</a></td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch01_env_mlflow_setup.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch01_env_mlflow_setup', true)}</div></td></tr>
            <tr><th scope="row">Part 1</th><td><b>Ch.02</b> 학습 최적화</td><td>Optimizer 5종, LR 스케줄러, 초기화, 규제화, Optuna</td><td><a class="code-link-pill py" href="#ch02-concept">이동 ↗</a></td><td><a class="code-link-pill viz" href="viz/ch02_train_opt_regularization.html" target="_blank" rel="noopener noreferrer">🎨 viz</a></td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch02_train_opt_regularization.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch02_train_opt_regularization', true)}</div></td></tr>
            <tr><th scope="row">Part 2</th><td><b>Ch.03</b> GPU 가속</td><td>AMP 혼합정밀도, Grad Accum, Profiler, DDP/compile</td><td><a class="code-link-pill py" href="#ch03-concept">이동 ↗</a></td><td><a class="code-link-pill viz" href="viz/ch03_gpu_amp_ddp_profiler.html" target="_blank" rel="noopener noreferrer">🎨 viz</a></td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch03_gpu_amp_ddp_profiler.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch03_gpu_amp_ddp_profiler', true)}</div></td></tr>
            <tr><th scope="row">Part 2</th><td><b>Ch.04</b> 모델 경량화</td><td>L1 프루닝, 지식 증류(KD), 대칭/비대칭 양자화·PTQ</td><td><a class="code-link-pill py" href="#ch04-concept">이동 ↗</a></td><td><a class="code-link-pill viz" href="viz/ch04_pruning_distill_quant.html" target="_blank" rel="noopener noreferrer">🎨 viz</a></td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch04_pruning_distill_quant.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch04_pruning_distill_quant', true)}</div></td></tr>
            <tr><th scope="row">Part 3</th><td><b>Ch.05</b> ONNX 가속</td><td>ONNX Export, np.allclose 검증, ORT p50/p95 벤치마크</td><td><a class="code-link-pill py" href="#ch05-concept">이동 ↗</a></td><td><a class="code-link-pill viz" href="viz/ch05_onnx_trt_benchmark.html" target="_blank" rel="noopener noreferrer">🎨 viz</a></td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch05_onnx_trt_benchmark.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch05_onnx_trt_benchmark', true)}</div></td></tr>
            <tr><th scope="row">Part 3</th><td><b>Ch.06</b> MLOps 서빙</td><td>FastAPI 추론 서버, 부하 테스트, 드리프트 감지 미들웨어</td><td><a class="code-link-pill py" href="#ch06-concept">이동 ↗</a></td><td><a class="code-link-pill viz" href="viz/ch06_fastapi_docker_serving.html" target="_blank" rel="noopener noreferrer">🎨 viz</a></td><td><div class="link-group">${codeLinkPill('doc', '교안', 'docs/ch06_fastapi_docker_serving.md')}${codeLinkPill('ipynb', '코드', 'chapters/ch06_fastapi_docker_serving', true)}</div></td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      abbr(el, [['KD', 'Knowledge Distillation'], ['SLI', 'Service Level Indicator'], ['SLA', 'Service Level Agreement']]);
    },
  });
})();
