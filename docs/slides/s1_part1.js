(function () {
  const { h } = DECK;
  const { title, card, abbr, partDividerSlide, diagramCard, vizLayout, codeNavSlide } = UI;

  /* Part 1 Intro */
  DECK.slide({
    id: 'p1-intro',
    part: 'p1',
    chap: 'Part 1 시작',
    theme: 'night',
    dots: true,
    title: 'Part 1. 재현 가능한 실습 환경·MLflow & 학습 최적화 (Ch.01~02)',
    notes: 'Part 1에서는 어떤 PC에서도 실행되는 CPU 자동 폴백 환경과 MLflow 3.x 추적 기반을 만든 뒤, Optimizer·LR 스케줄러·초기화·규제화·Optuna로 안정적인 학습 곡선을 확보합니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 1 · CHAPTERS 01–02',
        heading: '재현 환경·MLflow &amp; <span class="hl">학습 최적화</span>',
        diagramTitle: 'Part 1 학습 최적화 흐름',
        badge: '9 Slides',
        badgeBg: 'rgba(47,107,255,.22)',
        badgeFg: '#9DBBFF',
        steps: [
          { badge: 'CH01-1', title: 'CUDA / CPU 점검', sub: 'get_device("auto")', tone: 'blue' },
          { badge: 'CH01-2', title: 'MLflow SQLite', sub: '재현성 · Git 태그', tone: 'teal' },
          { badge: 'CH02-1', title: '가중치 초기화', sub: 'Xavier · Kaiming', tone: 'amber' },
          { badge: 'CH02-2', title: 'Optimizer · LR', sub: 'AdamW · Cosine', tone: 'green' },
          { badge: 'CH02-3', title: '규제화 · BN', sub: '과적합 억제', tone: 'violet' },
          { badge: 'CH02-4', title: 'Optuna HPO', sub: 'Nested Runs 비교', tone: 'blue' },
        ],
        rows: [
          ['Ch.01', '환경·MLflow 설정', 'CPU 자동 폴백, 양자화 엔진 선택, SQLite 백엔드 실험 추적', 'chapters/ch01_env_mlflow_setup'],
          ['Ch.02', '학습 최적화·규제화', 'Optimizer 5종, LR 스케줄러, 초기화, BN/Dropout, Optuna', 'chapters/ch02_train_opt_regularization'],
        ],
        highlights: [
          ['핵심 가치', '실험 수치 재현 & 수렴 안정화'],
          ['필수 습관', '모든 실험에 seed · commit hash 기록'],
        ],
        callout: '좋은 경량화와 서빙은 <b>재현 가능하고 안정적으로 수렴한 기준(Baseline) 모델</b>에서 출발합니다.',
        abbr: [['CUDA', 'Compute Unified Device Architecture'], ['HPO', 'Hyperparameter Optimization'], ['BN', 'Batch Normalization']],
      });
    },
  });

  /* Ch.01 Concept */
  DECK.slide({
    id: 'ch01-concept',
    part: 'p1',
    chap: 'Ch.01 · 개념',
    theme: 'paper',
    title: 'Ch.01 표준 실습 환경: CPU 자동 폴백과 MLflow 3.x SQLite 추적',
    notes: 'GPU가 없는 노트북이나 CI에서도 동일한 코드가 실행되고, MLflow 3.x에서 파일 백엔드 호환성 문제 없이 SQLite로 실험을 기록하는 구조를 설명합니다.',
    build(el, A) {
      const T = title(el, 'CH.01 · ENVIRONMENT & MLFLOW', '실패 없는 <span class="hb">CPU 자동 폴백</span>과 SQLite 실험 추적', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const top = diagramCard(el, {
        x: 100, y: 196, w: 1720, h: 256, pad: 18,
        title: 'shared/config.py 기반 표준 초기화 흐름',
        svg: UI.chainSvg([
          { badge: 'STEP 1', title: '환경 자동 감지', sub: 'CUDA / MPS / CPU', tone: 'blue' },
          { badge: 'STEP 2', title: '양자화 엔진 매칭', sub: 'qnnpack / fbgemm', tone: 'amber' },
          { badge: 'STEP 3', title: '시드·Git 해시 고정', sub: 'set_seed() · HEAD', tone: 'violet' },
          { badge: 'STEP 4', title: 'MLflow SQLite 기록', sub: 'sqlite:///mlflow.db', tone: 'green' },
        ], { boxH: 112, gap: 58 }),
        boxH: 178,
      });
      A(top, 'up', 0.08, { dur: 0.4 });

      const bot = card(el, { x: 100, y: 472, w: 1720, h: 420, pad: 24 });
      bot.innerHTML = `<div class="h4" style="margin-bottom:12px">초급자가 자주 겪는 환경 장애 vs 권장 표준 패턴</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="Ch.01 환경 설정 비교표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col" style="width:240px">항목</th><th scope="col">기존 방식의 한계</th><th scope="col">이 과정 권장 패턴</th><th scope="col" style="width:240px">확인 포인트</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">디바이스 선택</th><td><code>device="cuda"</code> 하드코딩 → CPU PC에서 실패</td><td><code>get_device("auto")</code> 자동 폴백</td><td>CUDA/CPU 동일 CLI 실행</td></tr>
              <tr><th scope="row">양자화 백엔드</th><td>x86(<code>fbgemm</code>)/ARM(<code>qnnpack</code>) 불일치 오류</td><td><code>get_quant_engine()</code> CPU 아키텍처 자동 매칭</td><td>Mac M시리즈 · Linux 호환</td></tr>
              <tr><th scope="row">MLflow 저장소</th><td><code>file://</code> 백엔드의 MLflow 3.x 호환성 이슈</td><td><code>sqlite:///...</code> URI + 명시적 <code>artifact_location</code></td><td>Run·Metric·Artifact 안정 저장</td></tr>
              <tr><th scope="row">실험 재현성</th><td>시드·코드 버전 누락으로 수치 불일치</td><td><code>set_seed()</code> + <code>git rev-parse --short HEAD</code></td><td>동일 조건 재실행 검증</td></tr>
            </tbody>
          </table>
        </div>`;
      A(bot, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['CLI', 'Command Line Interface'], ['MPS', 'Metal Performance Shaders'], ['DB', 'Database']]);
    },
  });

  /* Ch.01 Table */
  DECK.slide({
    id: 'ch01-table',
    part: 'p1',
    chap: 'Ch.01 · 비교표',
    theme: 'white',
    title: 'Ch.01 MLflow 실험 로깅 체크리스트 & 저장 항목 비교',
    notes: '실험을 기록할 때 Parameters, Metrics, Artifacts, Tags 네 가지 범주를 어떻게 분리하면 나중에 비교표 만들기가 쉬워지는지 정리합니다.',
    build(el, A) {
      const T = title(el, 'CH.01 · TRACKING CHECKLIST', '재현성을 보장하는 <span class="hl">MLflow 4대 기록 항목</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 202, w: 1720, h: 580, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="MLflow 4대 기록 항목 표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:210px">기록 범주</th><th scope="col">저장하는 데이터 예시</th><th scope="col" style="width:320px">저장 위치 / 방식</th><th scope="col" style="width:280px">실무 활용 이유</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">Params</th><td><code>lr</code>, <code>batch_size</code>, <code>seed</code>, <code>optimizer</code></td><td>SQLite 테이블 컬럼</td><td>하이퍼파라미터 조합 비교</td></tr>
            <tr><th scope="row">Metrics</th><td><code>train_loss</code>, <code>val_acc</code>, <code>p50_ms</code></td><td>Step별 시계열 수치</td><td>수렴 곡선·성능 회귀 탐지</td></tr>
            <tr><th scope="row">Artifacts</th><td>모델 <code>.pt</code>, 비교표 <code>.md</code>, 그래프 <code>.png</code></td><td><code>artifact_location</code> 디렉터리</td><td>배포 후보 모델·리포트 보관</td></tr>
            <tr><th scope="row">Tags</th><td><code>git_sha</code>, <code>device</code>, <code>quant_engine</code></td><td>Key-Value 메타데이터</td><td>하드웨어·코드 버전 추적</td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">Tip</span><span><b>env_diagnostics.py</b>로 현재 PC의 Python·PyTorch·CUDA·ONNX Runtime·양자화 엔진 상태를 한 번에 진단한 뒤 실험을 시작하세요.</span>`);
      A(kc, 'up', 0.2, { dur: 0.4 });
      abbr(el, [['SHA', 'Secure Hash Algorithm (Git 커밋 식별자)'], ['URI', 'Uniform Resource Identifier']]);
    },
  });

  /* Ch.01 Viz */
  DECK.slide({
    id: 'ch01-viz',
    part: 'p1',
    chap: 'Ch.01 · 시각화',
    theme: 'paper',
    title: 'Ch.01 시각화 대시보드: 환경 진단 & MLflow 추적 구조',
    notes: '다크 테마 대시보드로 Ch.01의 환경 점검 및 MLflow SQLite 아키텍처 핵심 지표를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'CH.01 · VISUAL DASHBOARD',
        heading: '환경 진단 &amp; <span class="hb">MLflow SQLite</span> 구조',
        href: 'viz/ch01_env_mlflow_setup.html',
        iframeTitle: 'Ch.01 환경 점검 및 MLflow SQLite 아키텍처 시각화 대시보드',
        leftTitle: '초급자 핵심 포인트',
        bullets: [
          '<b>1. 자동 폴백:</b> GPU가 없어도 에러 없이 CPU로 즉시 스모크 테스트가 통과해야 합니다.',
          '<b>2. SQLite 추적:</b> MLflow 3.x 권장 저장소인 <code>sqlite:///...</code>로 메타데이터와 아티팩트를 분리 저장합니다.',
          '<b>3. 재현성 템플릿:</b> 시드·Git 해시·환경 정보는 학습 코드 시작부에 표준화해 둡니다.',
        ],
        noteTitle: '체크 포인트',
        note: 'ARM64(Apple Silicon)와 x86_64 리눅스의 양자화 백엔드는 다르므로 반드시 get_quant_engine()을 사용합니다.',
        links: [
          ['py', 'shared/config.py', 'shared/config.py'],
          ['doc', 'Ch.01 교안', 'docs/ch01_env_mlflow_setup.md'],
        ],
        abbr: [['SQL', 'Structured Query Language'], ['CPU', 'Central Processing Unit']],
      });
    },
  });

  /* Ch.01 Code Links */
  DECK.slide({
    id: 'ch01-code',
    part: 'p1',
    chap: 'Ch.01 · GitHub 링크',
    theme: 'white',
    title: 'Ch.01 실습 코드 & 노트북 바로가기',
    notes: 'L1 입문 노트북 2개, L2 환경 진단 스크립트, L3 재현 가능한 학습 템플릿으로 연결됩니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'CH.01 · CODE & NOTEBOOKS',
        heading: 'Ch.01 <span class="hb">환경·MLflow</span> GitHub 링크 허브',
        docPath: 'docs/ch01_env_mlflow_setup.md',
        readmePath: 'chapters/ch01_env_mlflow_setup/README.md',
        vizHref: 'viz/ch01_env_mlflow_setup.html',
        flowSteps: [
          { badge: 'L1-01', title: 'CUDA/CPU 점검', sub: '디바이스·엔진', tone: 'blue' },
          { badge: 'L1-02', title: 'MLflow 로깅', sub: 'SQLite 추적', tone: 'teal' },
          { badge: 'L2', title: '환경 진단 CLI', sub: 'env_diagnostics', tone: 'amber' },
          { badge: 'L3', title: '재현 템플릿', sub: 'seed + git SHA', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_cuda_env_check', desc: 'CUDA/CPU 가용성, 양자화 엔진, PyTorch 버전 자동 점검', output: '환경 진단 요약표', links: [['ipynb', '.ipynb', 'chapters/ch01_env_mlflow_setup/L1_intro/01_cuda_env_check.ipynb'], ['py', '.py', 'chapters/ch01_env_mlflow_setup/L1_intro/01_cuda_env_check.py']] },
          { level: 'L1_intro', title: '02_mlflow_basic_logging', desc: 'SQLite 백엔드 MLflow에 Params/Metrics/Artifacts 기본 기록', output: 'mlflow.db / artifacts', links: [['ipynb', '.ipynb', 'chapters/ch01_env_mlflow_setup/L1_intro/02_mlflow_basic_logging.ipynb'], ['py', '.py', 'chapters/ch01_env_mlflow_setup/L1_intro/02_mlflow_basic_logging.py']] },
          { level: 'L2_practice', title: 'env_diagnostics.py', desc: '로컬·Docker·CI 환경 상태를 JSON/Markdown으로 종합 리포팅', output: 'env_report.json', links: [['l2', '.py', 'chapters/ch01_env_mlflow_setup/L2_practice/env_diagnostics.py']] },
          { level: 'L3_advanced', title: 'reproducible_train_template.py', desc: '시드 고정·Git 커밋 태그·체크포인트 저장을 포함한 표준 템플릿', output: '재현 가능한 Run 기록', links: [['l3', '.py', 'chapters/ch01_env_mlflow_setup/L3_advanced/reproducible_train_template.py']] },
        ],
      });
    },
  });

  /* Ch.02 Concept */
  DECK.slide({
    id: 'ch02-concept',
    part: 'p1',
    chap: 'Ch.02 · 개념',
    theme: 'paper',
    title: 'Ch.02 학습 최적화 5단계: 초기화·Optimizer·LR·규제화·Optuna',
    notes: '모델 구조를 바꾸지 않고도 학습 속도와 일반화 성능을 크게 높이는 5가지 핵심 레버를 직관적으로 연결합니다.',
    build(el, A) {
      const T = title(el, 'CH.02 · TRAINING OPTIMIZATION', '수렴과 일반화를 결정하는 <span class="hb">학습 최적화 5단계</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const top = diagramCard(el, {
        x: 100, y: 196, w: 1720, h: 256, pad: 18,
        title: '안정적인 수렴 & 과적합 방지를 위한 조합 순서',
        svg: UI.chainSvg([
          { badge: '1', title: '가중치 초기화', sub: 'Xavier / Kaiming', tone: 'slate' },
          { badge: '2', title: 'Optimizer', sub: 'SGD / AdamW', tone: 'blue' },
          { badge: '3', title: 'LR Scheduler', sub: 'Warmup + Cosine', tone: 'amber' },
          { badge: '4', title: '규제화 · BN', sub: 'Dropout · L2', tone: 'violet' },
          { badge: '5', title: 'Optuna HPO', sub: 'TPE 자동 탐색', tone: 'green' },
        ], { boxH: 112, gap: 46 }),
        boxH: 178,
      });
      A(top, 'up', 0.08, { dur: 0.4 });

      const bot = card(el, { x: 100, y: 472, w: 1720, h: 420, pad: 24 });
      bot.innerHTML = `<div class="h4" style="margin-bottom:12px">기법별 한눈에 이해하기 (언제 무엇을 쓰나?)</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="Ch.02 학습 최적화 핵심 기법 표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col" style="width:210px">영역</th><th scope="col">대표 선택지</th><th scope="col">초급자 직관 (왜 필요한가?)</th><th scope="col" style="width:240px">기대 효과</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">가중치 초기화</th><td>Xavier(Glorot), Kaiming(He)</td><td>출발점 분산이 너무 크거나 작으면 기울기가 폭주·소실됨</td><td>깊은 층 활성화 분산 보존</td></tr>
              <tr><th scope="row">Optimizer</th><td>SGD+Momentum, AdaGrad, RMSProp, Adam, AdamW</td><td>가중치 감쇠를 분리한 AdamW가 현대 딥러닝의 기본값</td><td>손실 곡면 안정·빠른 수렴</td></tr>
              <tr><th scope="row">LR Scheduler</th><td>StepLR, CosineAnnealing, Warmup+Cosine</td><td>초반엔 조심스럽게(Warmup), 후반엔 부드럽게(Cosine) 감속</td><td>발산 완화 · 최적점 안착</td></tr>
              <tr><th scope="row">규제화 · BN</th><td>L2 Weight Decay, Dropout, BatchNorm, Label Smoothing</td><td>훈련 데이터만 외우는 과적합을 막고 학습 분포를 안정화</td><td>Train/Val 갭 축소</td></tr>
              <tr><th scope="row">HPO</th><td>Optuna TPE Sampler + MLflow Nested Runs</td><td>사람의 감으로 찍던 하이퍼파라미터를 체계적으로 탐색</td><td>Before/After 자동 비교</td></tr>
            </tbody>
          </table>
        </div>`;
      A(bot, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['LR', 'Learning Rate'], ['SGD', 'Stochastic Gradient Descent'], ['BN', 'Batch Normalization']]);
    },
  });

  /* Ch.02 Table */
  DECK.slide({
    id: 'ch02-table',
    part: 'p1',
    chap: 'Ch.02 · 비교표',
    theme: 'white',
    title: 'Ch.02 Optimizer 5종 & LR Scheduler 3종 실전 선택표',
    notes: '가장 많이 비교되는 Adam vs AdamW 차이와 Warmup+Cosine이 선호되는 이유를 표로 정리했습니다.',
    build(el, A) {
      const T = title(el, 'CH.02 · COMPARISON TABLE', '<span class="hl">Optimizer 5종</span> 특성 &amp; 추천 조합 비교', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 198, w: 1720, h: 590, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="Optimizer 5종 비교표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:220px">Optimizer</th><th scope="col" style="width:180px">학습률 민감도</th><th scope="col">특징 &amp; 작동 직관</th><th scope="col" style="width:260px">추천 사용 상황</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">SGD + Momentum</th><td>높음</td><td>관성을 더해 진동을 줄임. 튜닝 시 최고 일반화 성능</td><td>대규모 CNN 정밀 학습</td></tr>
            <tr><th scope="row">AdaGrad</th><td>낮음</td><td>누적 제곱 기울기로 자주 갱신된 가중치 보폭 축소</td><td>희소 피처(텍스트·추천)</td></tr>
            <tr><th scope="row">RMSProp</th><td>중간</td><td>지수이동평균으로 보폭 소실 문제를 완화</td><td>RNN·비정상 손실 곡면</td></tr>
            <tr><th scope="row">Adam</th><td>낮음</td><td>Momentum + RMSProp 결합으로 빠르게 초기 수렴</td><td>프로토타입·빠른 검증</td></tr>
            <tr><th scope="row">AdamW</th><td>낮음</td><td>Weight Decay를 기울기 업데이트와 분리(Decoupled)</td><td><b>현대 CV/LLM 기본 권장</b></td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">핵심</span><span><b>BatchNorm</b>은 학습 시 배치 통계를, 추론 시 <code>running_mean/var</code>를 쓰므로 평가·추론 전에는 반드시 <code>model.eval()</code>을 호출하세요.</span>`);
      A(kc, 'up', 0.22, { dur: 0.4 });
      abbr(el, [['L2', 'Ridge / Weight Decay 규제'], ['TPE', 'Tree-structured Parzen Estimator']]);
    },
  });

  /* Ch.02 Viz */
  DECK.slide({
    id: 'ch02-viz',
    part: 'p1',
    chap: 'Ch.02 · 시각화',
    theme: 'paper',
    title: 'Ch.02 시각화 대시보드: 학습 최적화 & Optuna HPO 파이프라인',
    notes: '다크 테마 대시보드에서 초기화부터 Optuna 탐색까지 이어지는 전체 흐름과 핵심 지표를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'CH.02 · VISUAL DASHBOARD',
        heading: '학습 최적화 &amp; <span class="hb">Optuna HPO</span> 대시보드',
        href: 'viz/ch02_train_opt_regularization.html',
        iframeTitle: 'Ch.02 학습 최적화와 규제화 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>1. 초기화 먼저:</b> ReLU 계열은 <b>Kaiming(He)</b>, Sigmoid/Tanh 계열은 <b>Xavier(Glorot)</b>가 기본입니다.',
          '<b>2. AdamW + Cosine:</b> 별도 이유가 없다면 AdamW와 Warmup+Cosine 스케줄러로 시작하세요.',
          '<b>3. 일반화 리포트:</b> 훈련 정확도만 보지 말고 Train/Val 갭을 <code>generalization_report.py</code>로 추적합니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: 'Optuna trial 수가 많아지면 MLflow Nested Runs로 묶어야 비교표가 깔끔하게 정리됩니다.',
        links: [
          ['l2', 'optuna_hpo_runner.py', 'chapters/ch02_train_opt_regularization/L2_practice/optuna_hpo_runner.py'],
          ['doc', 'Ch.02 교안', 'docs/ch02_train_opt_regularization.md'],
        ],
        abbr: [['ReLU', 'Rectified Linear Unit'], ['Val', 'Validation Set']],
      });
    },
  });

  /* Ch.02 Code Links */
  DECK.slide({
    id: 'ch02-code',
    part: 'p1',
    chap: 'Ch.02 · GitHub 링크',
    theme: 'white',
    title: 'Ch.02 실습 코드 & 노트북 바로가기',
    notes: 'L1 핵심 기법 노트북 4종과 L2 Optuna HPO·일반화 리포트 스크립트 링크를 한 곳에 모았습니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'CH.02 · CODE & NOTEBOOKS',
        heading: 'Ch.02 <span class="hb">학습 최적화·규제화</span> GitHub 링크 허브',
        docPath: 'docs/ch02_train_opt_regularization.md',
        readmePath: 'chapters/ch02_train_opt_regularization/README.md',
        vizHref: 'viz/ch02_train_opt_regularization.html',
        flowSteps: [
          { badge: 'L1-01', title: 'Optimizer 비교', sub: 'SGD ~ AdamW', tone: 'blue' },
          { badge: 'L1-02', title: 'LR Scheduler', sub: 'Step / Cosine', tone: 'teal' },
          { badge: 'L1-03', title: '가중치 초기화', sub: 'Xavier / Kaiming', tone: 'amber' },
          { badge: 'L1-04', title: '규제화 · BN', sub: '과적합 방지', tone: 'violet' },
          { badge: 'L2', title: 'Optuna & 리포트', sub: 'HPO 자동 탐색', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_optimizers_compare', desc: 'SGD, Momentum, AdaGrad, RMSProp, Adam, AdamW 수렴 속도 비교', output: 'optimizer 비교표', links: [['ipynb', '.ipynb', 'chapters/ch02_train_opt_regularization/L1_intro/01_optimizers_compare.ipynb'], ['py', '.py', 'chapters/ch02_train_opt_regularization/L1_intro/01_optimizers_compare.py']] },
          { level: 'L1_intro', title: '02_lr_schedulers', desc: 'StepLR, CosineAnnealingLR, Linear Warmup+Cosine 곡선 비교', output: 'LR 스케줄 지표', links: [['ipynb', '.ipynb', 'chapters/ch02_train_opt_regularization/L1_intro/02_lr_schedulers.ipynb'], ['py', '.py', 'chapters/ch02_train_opt_regularization/L1_intro/02_lr_schedulers.py']] },
          { level: 'L1_intro', title: '03_weight_init', desc: 'Random vs Xavier vs Kaiming 초기화별 활성화 분산 관찰', output: '분산 비교 로그', links: [['ipynb', '.ipynb', 'chapters/ch02_train_opt_regularization/L1_intro/03_weight_init.ipynb'], ['py', '.py', 'chapters/ch02_train_opt_regularization/L1_intro/03_weight_init.py']] },
          { level: 'L1_intro', title: '04_regularization_bn', desc: 'L2 Weight Decay, Dropout, BatchNorm, Label Smoothing 효과 비교', output: '일반화 갭 표', links: [['ipynb', '.ipynb', 'chapters/ch02_train_opt_regularization/L1_intro/04_regularization_bn.ipynb'], ['py', '.py', 'chapters/ch02_train_opt_regularization/L1_intro/04_regularization_bn.py']] },
          { level: 'L2_practice', title: 'optuna_hpo_runner.py', desc: 'Optuna TPE Sampler와 MLflow Nested Runs 연동 자동 탐색', output: 'best_params.json', links: [['l2', '.py', 'chapters/ch02_train_opt_regularization/L2_practice/optuna_hpo_runner.py']] },
          { level: 'L2_practice', title: 'generalization_report.py', desc: 'Train/Val 손실·정확도 갭과 규제화 Before/After 리포트 생성', output: 'report.md / .json', links: [['l2', '.py', 'chapters/ch02_train_opt_regularization/L2_practice/generalization_report.py']] },
        ],
      });
    },
  });
})();
