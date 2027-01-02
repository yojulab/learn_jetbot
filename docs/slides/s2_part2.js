(function () {
  const { h } = DECK;
  const { title, card, abbr, partDividerSlide, diagramCard, vizLayout, codeNavSlide } = UI;

  /* Part 2 Intro */
  DECK.slide({
    id: 'p2-intro',
    part: 'p2',
    chap: 'Part 2 시작',
    theme: 'night',
    dots: true,
    title: 'Part 2. GPU 가속 학습 & 모델 경량화 (Ch.03~04)',
    notes: 'Part 2에서는 GPU 메모리·연산 병목을 푸는 AMP·Grad Accumulation·Profiler·DDP/compile과, 배포용 모델 크기를 줄이는 프루닝·지식 증류·INT8 양자화를 배웁니다.',
    build(el, A) {
      partDividerSlide(el, A, {
        kicker: 'PART 2 · CHAPTERS 03–04',
        heading: 'GPU 가속 학습 &amp; <span class="hl">모델 경량화</span>',
        diagramTitle: 'Part 2 가속 & 경량화 흐름',
        badge: '9 Slides',
        badgeBg: 'rgba(245,165,36,.22)',
        badgeFg: '#FDE68A',
        steps: [
          { badge: 'CH03-1', title: 'torch.profiler', sub: '병목 먼저 식별', tone: 'slate' },
          { badge: 'CH03-2', title: 'AMP (FP16/BF16)', sub: '속도↑ · VRAM↓', tone: 'amber' },
          { badge: 'CH03-3', title: 'Grad Accum · DDP', sub: '가상 배치 · 분산', tone: 'blue' },
          { badge: 'CH04-1', title: 'Pruning + 복구 FT', sub: '불필요 가중치 제거', tone: 'violet' },
          { badge: 'CH04-2', title: 'Knowledge Distill', sub: 'Teacher → Student', tone: 'teal' },
          { badge: 'CH04-3', title: 'INT8 PTQ 양자화', sub: '용량 ~1/4 축소', tone: 'green' },
        ],
        rows: [
          ['Ch.03', 'GPU 프로파일링·AMP·DDP', 'AMP 혼합정밀도, Grad Accumulation, Profiler, DDP/compile', 'chapters/ch03_gpu_amp_ddp_profiler'],
          ['Ch.04', '프루닝·증류·양자화', 'L1 프루닝, 지식 증류(KD), 대칭/비대칭 양자화·PTQ', 'chapters/ch04_pruning_distill_quant'],
        ],
        highlights: [
          ['학습 효율', '계측 기반 병목 제거 & 정밀도 축소'],
          ['경량화 전략', '상황별 프루닝 / 증류 / INT8 선택'],
        ],
        callout: '<b>측정하지 않고 최적화하지 마세요.</b> Profiler로 병목을 확인한 뒤 AMP와 경량화를 순서대로 적용합니다.',
        abbr: [['AMP', 'Automatic Mixed Precision'], ['DDP', 'Distributed Data Parallel'], ['PTQ', 'Post-Training Quantization']],
      });
    },
  });

  /* Ch.03 Concept */
  DECK.slide({
    id: 'ch03-concept',
    part: 'p2',
    chap: 'Ch.03 · 개념',
    theme: 'paper',
    title: 'Ch.03 GPU 가속 학습 파이프라인: Profiler → AMP → Grad Accum → DDP',
    notes: '무턱대고 GPU를 늘리기 전에 병목을 먼저 측정(Profiler)하고, AMP와 Gradient Accumulation으로 단일 GPU 효율을 극대화한 뒤 DDP와 torch.compile로 확장합니다.',
    build(el, A) {
      const T = title(el, 'CH.03 · GPU ACCELERATION & PROFILER', '느린 학습과 OOM을 해결하는 <span class="hb">4단계 가속 파이프라인</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const top = diagramCard(el, {
        x: 100, y: 196, w: 1720, h: 256, pad: 18,
        title: '계측 기반 GPU 학습 가속 순서',
        svg: UI.chainSvg([
          { badge: 'STEP 1', title: 'torch.profiler', sub: 'CPU/CUDA 병목 식별', tone: 'slate' },
          { badge: 'STEP 2', title: 'AMP (FP16/BF16)', sub: 'GradScaler 안전 스케일', tone: 'amber' },
          { badge: 'STEP 3', title: 'Grad Accumulation', sub: '작은 VRAM에 큰 배치', tone: 'blue' },
          { badge: 'STEP 4', title: 'DDP & torch.compile', sub: '멀티 GPU · 그래프 융합', tone: 'green' },
        ], { boxH: 112, gap: 58 }),
        boxH: 178,
      });
      A(top, 'up', 0.08, { dur: 0.4 });

      const bot = card(el, { x: 100, y: 472, w: 1720, h: 420, pad: 24 });
      bot.innerHTML = `<div class="h4" style="margin-bottom:12px">CUDA 환경 vs CPU 환경 안전 폴백 전략</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="Ch.03 기법별 CUDA/CPU 폴백 표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col" style="width:230px">가속 기법</th><th scope="col">CUDA GPU 환경</th><th scope="col">CPU 환경 안전 폴백</th><th scope="col" style="width:260px">핵심 검증 지표</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">AMP (autocast)</th><td>FP16 + <code>GradScaler</code> 활성화</td><td>BF16 (미지원 시 FP32)</td><td><code>p50_ms</code>, <code>fps</code>, <code>mem_mb</code></td></tr>
              <tr><th scope="row">Grad Accumulation</th><td>마이크로 배치 누적 후 <code>step()</code></td><td>동일 알고리즘 수치 검증</td><td><code>loss_diff</code>, <code>max_grad_diff</code></td></tr>
              <tr><th scope="row">torch.profiler</th><td><code>CPU + CUDA</code> 동시 이벤트 수집</td><td><code>CPU</code> 활동 기준 테이블 출력</td><td><code>cpu_total_ms</code>, <code>self_cpu_mem_kb</code></td></tr>
              <tr><th scope="row">DDP 분산학습</th><td><code>nccl</code> 백엔드 멀티 GPU 동기화</td><td><code>gloo</code> 또는 단일 프로세스</td><td><code>rank / world_size</code> 상태</td></tr>
              <tr><th scope="row">torch.compile</th><td>Inductor 그래프 컴파일 가속</td><td>예외·드라이런 시 Eager 폴백</td><td>Eager 대비 <code>p50_ms</code>, <code>fps</code></td></tr>
            </tbody>
          </table>
        </div>`;
      A(bot, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['FP16', '16-bit Floating Point'], ['BF16', 'Brain Floating Point 16'], ['NCCL', 'NVIDIA Collective Comm. Library']]);
    },
  });

  /* Ch.03 Table */
  DECK.slide({
    id: 'ch03-table',
    part: 'p2',
    chap: 'Ch.03 · 비교표',
    theme: 'white',
    title: 'Ch.03 FP32 vs FP16(AMP) vs BF16 정밀도 특성 비교',
    notes: 'FP16은 지수 범위가 좁아 언더플로우 방지를 위해 GradScaler가 필요하지만, BF16은 FP32와 동일한 지수 범위를 가져 스케일러 없이도 안정적입니다.',
    build(el, A) {
      const T = title(el, 'CH.03 · PRECISION COMPARISON', '<span class="hl">FP32 · FP16(AMP) · BF16</span> 정밀도 &amp; 안정성 비교', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const c = card(el, { x: 100, y: 202, w: 1720, h: 560, pad: 24 });
      c.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="정밀도 포맷 비교표">
        <table class="tbl">
          <thead>
            <tr><th scope="col" style="width:190px">데이터 타입</th><th scope="col" style="width:170px">비트 폭</th><th scope="col" style="width:240px">지수 / 가수 구성</th><th scope="col">GradScaler 필요 여부</th><th scope="col" style="width:280px">권장 환경</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">FP32</th><td>32-bit</td><td>8-bit / 23-bit</td><td>불필요 (기본 정밀도)</td><td>수치 기준선(Baseline) 검증</td></tr>
            <tr><th scope="row">FP16</th><td>16-bit</td><td>5-bit / 10-bit</td><td><b>필수</b> (언더플로우 방지)</td><td>NVIDIA T4 · V100 등 Tensor Core</td></tr>
            <tr><th scope="row">BF16</th><td>16-bit</td><td>8-bit / 7-bit</td><td>불필요 (넓은 지수 범위)</td><td>Ampere(A100/RTX30+) 이상 GPU</td></tr>
          </tbody>
        </table>
      </div>`;
      A(c, 'up', 0.1, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">핵심</span><span><b>Gradient Accumulation</b>은 <code>loss = loss / accum_steps</code>로 나눈 뒤 <code>backward()</code>를 누적 호출해 큰 배치와 동일한 기울기 크기를 맞춥니다.</span>`);
      A(kc, 'up', 0.22, { dur: 0.4 });
      abbr(el, [['OOM', 'Out Of Memory'], ['FLOPs', 'Floating Point Operations']]);
    },
  });

  /* Ch.03 Viz */
  DECK.slide({
    id: 'ch03-viz',
    part: 'p2',
    chap: 'Ch.03 · 시각화',
    theme: 'paper',
    title: 'Ch.03 시각화 대시보드: AMP · 프로파일러 · DDP 파이프라인',
    notes: 'Ch.03의 GPU 가속 파이프라인과 CPU 폴백 전략을 다크 테마 대시보드로 한눈에 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'CH.03 · VISUAL DASHBOARD',
        heading: 'AMP · Profiler · <span class="hb">DDP 가속</span> 대시보드',
        href: 'viz/ch03_gpu_amp_ddp_profiler.html',
        iframeTitle: 'Ch.03 GPU 프로파일링, AMP, 분산학습 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>1. 병목 측정 먼저:</b> 데이터 로딩이 느린데 모델만 컴파일하면 체감 속도가 오르지 않습니다.',
          '<b>2. AMP 기본 적용:</b> VRAM 사용량을 줄이고 Tensor Core 연산 효율을 끌어올립니다.',
          '<b>3. 누적 배치 검증:</b> <code>02_grad_accumulation</code>에서 단일 큰 배치와 기울기 차이를 직접 비교합니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: 'torch.compile 첫 실행은 그래프 컴파일 오버헤드가 있으므로 워밍업 이후 지연시간을 측정하세요.',
        links: [
          ['l2', 'torch_profiler_diagnose.py', 'chapters/ch03_gpu_amp_ddp_profiler/L2_practice/torch_profiler_diagnose.py'],
          ['doc', 'Ch.03 교안', 'docs/ch03_gpu_amp_ddp_profiler.md'],
        ],
        abbr: [['DDP', 'Distributed Data Parallel'], ['FPS', 'Frames Per Second']],
      });
    },
  });

  /* Ch.03 Code Links */
  DECK.slide({
    id: 'ch03-code',
    part: 'p2',
    chap: 'Ch.03 · GitHub 링크',
    theme: 'white',
    title: 'Ch.03 실습 코드 & 노트북 바로가기',
    notes: 'L1 AMP·Grad Accumulation 노트북 2종, L2 Profiler 진단, L3 DDP/torch.compile 데모 링크입니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'CH.03 · CODE & NOTEBOOKS',
        heading: 'Ch.03 <span class="hb">GPU 가속·프로파일링</span> GitHub 링크 허브',
        docPath: 'docs/ch03_gpu_amp_ddp_profiler.md',
        readmePath: 'chapters/ch03_gpu_amp_ddp_profiler/README.md',
        vizHref: 'viz/ch03_gpu_amp_ddp_profiler.html',
        flowSteps: [
          { badge: 'L1-01', title: 'AMP 혼합정밀도', sub: 'autocast · Scaler', tone: 'amber' },
          { badge: 'L1-02', title: 'Grad Accum', sub: '가상 배치 누적', tone: 'blue' },
          { badge: 'L2', title: 'torch.profiler', sub: '병목 진단 테이블', tone: 'violet' },
          { badge: 'L3', title: 'DDP & compile', sub: '분산 · 그래프 가속', tone: 'green' },
        ],
        files: [
          { level: 'L1_intro', title: '01_amp_mixed_precision', desc: 'FP32 대비 AMP(FP16/BF16) 지연시간·VRAM·손실 비교', output: 'AMP 비교 리포트', links: [['ipynb', '.ipynb', 'chapters/ch03_gpu_amp_ddp_profiler/L1_intro/01_amp_mixed_precision.ipynb'], ['py', '.py', 'chapters/ch03_gpu_amp_ddp_profiler/L1_intro/01_amp_mixed_precision.py']] },
          { level: 'L1_intro', title: '02_grad_accumulation', desc: '큰 배치 1회와 마이크로 배치 누적 N회의 loss/grad 일치 검증', output: 'max_grad_diff 로그', links: [['ipynb', '.ipynb', 'chapters/ch03_gpu_amp_ddp_profiler/L1_intro/02_grad_accumulation.ipynb'], ['py', '.py', 'chapters/ch03_gpu_amp_ddp_profiler/L1_intro/02_grad_accumulation.py']] },
          { level: 'L2_practice', title: 'torch_profiler_diagnose.py', desc: '연산자별 CPU/CUDA 실행 시간과 메모리 상위 병목 추출', output: 'profiler 요약표', links: [['l2', '.py', 'chapters/ch03_gpu_amp_ddp_profiler/L2_practice/torch_profiler_diagnose.py']] },
          { level: 'L3_advanced', title: 'ddp_and_compile_demo.py', desc: 'DDP(nccl/gloo) 초기화와 torch.compile(Eager 폴백) 비교', output: 'Eager vs Compile 표', links: [['l3', '.py', 'chapters/ch03_gpu_amp_ddp_profiler/L3_advanced/ddp_and_compile_demo.py']] },
        ],
      });
    },
  });

  /* Ch.04 Concept */
  DECK.slide({
    id: 'ch04-concept',
    part: 'p2',
    chap: 'Ch.04 · 개념',
    theme: 'paper',
    title: 'Ch.04 모델 경량화 3대 축: 프루닝 · 지식 증류 · 양자화',
    notes: '배포 환경(서버/엣지/모바일)의 용량·지연 제약을 맞추기 위해 가중치를 제거(Pruning), 지식을 전이(KD), 비트 수를 줄이는(Quantization) 3가지 전략을 이해합니다.',
    build(el, A) {
      const T = title(el, 'CH.04 · MODEL COMPRESSION', '정확도는 지키고 크기는 줄이는 <span class="hb">경량화 3대 축</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const top = diagramCard(el, {
        x: 100, y: 196, w: 1720, h: 256, pad: 18,
        title: 'Baseline FP32 모델에서 경량화 결과 리포트까지',
        svg: UI.chainSvg([
          { badge: 'BASELINE', title: 'FP32 기준 모델', sub: '정확도·크기 측정', tone: 'slate' },
          { badge: 'PRUNE', title: 'L1 프루닝', sub: '불필요 가중치/채널 제거', tone: 'violet' },
          { badge: 'DISTILL', title: '지식 증류 (KD)', sub: 'Teacher → Student', tone: 'blue' },
          { badge: 'QUANT', title: 'INT8 PTQ 양자화', sub: 'Affine / Symmetric', tone: 'green' },
        ], { boxH: 112, gap: 58 }),
        boxH: 178,
      });
      A(top, 'up', 0.08, { dur: 0.4 });

      const bot = card(el, { x: 100, y: 472, w: 1720, h: 420, pad: 24 });
      bot.innerHTML = `<div class="h4" style="margin-bottom:12px">초급자 눈높이 경량화 3대 기법 핵심 요약</div>
        <div class="mini-card-grid" style="grid-template-columns:repeat(3,1fr);margin-top:8px">
          <div class="mini-card"><strong>✂️ 프루닝 (Pruning)</strong><span>크기가 작은 가중치나 채널을 0으로 만들거나 제거합니다. 적용 직후 떨어진 정확도는 <b>Recovery Fine-tuning</b>으로 복구합니다.</span></div>
          <div class="mini-card"><strong>🎓 지식 증류 (Knowledge Distillation)</strong><span>큰 교사(Teacher) 모델의 부드러운 확률 분포(Temperature <code>T</code>)를 작은 학생(Student) 모델이 따라 배우게 합니다.</span></div>
          <div class="mini-card"><strong>🔢 양자화 (Quantization)</strong><span>32비트 실수(FP32)를 8비트 정수(INT8)로 매핑해 <b>모델 크기를 약 1/4</b>로 줄이고 정수 연산으로 가속합니다.</span></div>
        </div>
        <div class="table-wrapper" style="margin-top:18px" tabindex="0" role="region" aria-label="양자화 수식 요약표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col" style="width:220px">양자화 방식</th><th scope="col">특징 (영점 Zero-Point)</th><th scope="col">유리한 텐서 분포</th></tr></thead>
            <tbody>
              <tr><th scope="row">Symmetric (대칭)</th><td>Zero-Point = 0 고정, <code>[-127, 127]</code> 대칭 매핑</td><td>가중치(Weights) 등 0 중심 분포</td></tr>
              <tr><th scope="row">Affine (비대칭)</th><td>Scale + Zero-Point 사용, <code>[0, 255]</code> 전체 활용</td><td>ReLU 활성화 출력 등 비대칭 분포</td></tr>
            </tbody>
          </table>
        </div>`;
      A(bot, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['SQNR', 'Signal-to-Quantization-Noise Ratio'], ['INT8', '8-bit Integer'], ['FT', 'Fine-Tuning']]);
    },
  });

  /* Ch.04 Table — Spacious 2-column branchSvg + right comparison table */
  DECK.slide({
    id: 'ch04-table',
    part: 'p2',
    chap: 'Ch.04 · 선택 가이드',
    theme: 'white',
    title: 'Ch.04 경량화 전략 선택기: Pruning vs KD vs INT8 PTQ',
    notes: '목표가 파일 크기 절감인지, 구조적 연산량 감소인지, 추가 학습 없는 빠른 적용인지에 따라 적절한 경량화 전략을 선택합니다.',
    build(el, A) {
      const T = title(el, 'CH.04 · COMPRESSION STRATEGY SELECTOR', '목표별 <span class="hl">경량화 전략 선택기</span> (Pruning / KD / PTQ)', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const left = diagramCard(el, {
        x: 100, y: 196, w: 780, h: 690, pad: 22,
        title: '1 → 3 경량화 전략 분기 선택도',
        badge: 'Strategy Map',
        svg: UI.branchSvg({
          source: { badge: 'MODEL', title: 'FP32 Baseline', sub: '정확도·지연 기준', tone: 'slate' },
          rowH: 132,
          rowGap: 38,
          curveW: 54,
          ariaLabel: 'FP32 기준 모델에서 Pruning, Knowledge Distillation, INT8 PTQ로 분기하는 경량화 전략 선택도',
          branches: [
            { edge: '희소화', title: 'Pruning', sub: 'L1 Unstructured / Structured', tone: 'violet' },
            { edge: '소형화', title: 'Knowledge Distillation', sub: 'Teacher → Student KL Loss', tone: 'blue' },
            { edge: '정수화', title: 'INT8 PTQ', sub: '추가 학습 없는 즉시 축소', tone: 'green' },
          ],
        }),
        boxH: 595,
      });
      A(left, 'up', 0.1, { dur: 0.42 });

      const right = card(el, { x: 906, y: 196, w: 914, h: 690, pad: 24 });
      right.innerHTML = `
        <div class="h4" style="margin-bottom:14px">경량화 전략별 장단점 &amp; 주의사항 비교</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="프루닝, 지식 증류, INT8 PTQ 비교표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col" style="width:170px">전략</th><th scope="col">핵심 장점</th><th scope="col">초급자 주의사항</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">L1 Unstructured<br>Pruning</th><td>높은 희소성 확보가 쉽고 정확도 하락이 완만함</td><td>희소 커널 미지원 환경에서는 추론 가속이 제한적</td></tr>
              <tr><th scope="row">L1 Structured<br>Pruning</th><td>채널/필터 자체를 축소해 실제 연산량(FLOPs) 감소</td><td>급격한 비율 적용 시 정확도 하락 → Recovery FT 필요</td></tr>
              <tr><th scope="row">Knowledge<br>Distillation</th><td>작은 Student 구조로 높은 일반화 성능 유지</td><td>Temperature <code>T</code>와 <code>alpha</code> 가중치 균형 튜닝 필요</td></tr>
              <tr><th scope="row">INT8 PTQ</th><td>재학습 없이 빠른 경량화 &amp; 모델 용량 약 1/4 축소</td><td>ARM64(<code>qnnpack</code>) / x86(<code>fbgemm</code>) 백엔드 호환 확인</td></tr>
              <tr><th scope="row">Pruning<br>Recovery FT</th><td>프루닝 직후 손실된 정확도를 효과적으로 복구</td><td><code>prune.remove()</code>는 반드시 미세조정 종료 후 호출</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['KL', 'Kullback-Leibler Divergence'], ['PTQ', 'Post-Training Quantization']]);
    },
  });

  /* Ch.04 Viz */
  DECK.slide({
    id: 'ch04-viz',
    part: 'p2',
    chap: 'Ch.04 · 시각화',
    theme: 'paper',
    title: 'Ch.04 시각화 대시보드: 프루닝·지식 증류·양자화 흐름',
    notes: '다크 테마 대시보드에서 경량화 3대 축의 핵심 지표와 연결 구조를 확인합니다.',
    build(el, A) {
      vizLayout(el, A, {
        kicker: 'CH.04 · VISUAL DASHBOARD',
        heading: '프루닝·증류·양자화 <span class="hb">시각화 대시보드</span>',
        href: 'viz/ch04_pruning_distill_quant.html',
        iframeTitle: 'Ch.04 프루닝, 지식 증류, 양자화 시각화 대시보드',
        leftTitle: '입문자 핵심 포인트',
        bullets: [
          '<b>1. 양자화 직관:</b> <code>03_quantization_math</code>로 Scale, Zero-Point, SQNR 오차를 숫자로 직접 확인합니다.',
          '<b>2. 엔진 자동 매칭:</b> PTQ 실행 전 <code>get_quant_engine()</code>으로 현재 CPU에 맞는 백엔드를 선택합니다.',
          '<b>3. 복구 순서:</b> 프루닝 → Recovery Fine-tuning → <code>prune.remove()</code> 순서를 반드시 지킵니다.',
        ],
        noteTitle: '초급자 주의사항',
        note: '실전에서는 단일 기법보다 Pruning/KD로 구조를 줄인 뒤 INT8 양자화를 결합하는 경우가 많습니다.',
        links: [
          ['l2', 'ptq_int8_evaluator.py', 'chapters/ch04_pruning_distill_quant/L2_practice/ptq_int8_evaluator.py'],
          ['doc', 'Ch.04 교안', 'docs/ch04_pruning_distill_quant.md'],
        ],
        abbr: [['FP32', '32-bit Floating Point'], ['INT8', '8-bit Integer']],
      });
    },
  });

  /* Ch.04 Code Links */
  DECK.slide({
    id: 'ch04-code',
    part: 'p2',
    chap: 'Ch.04 · GitHub 링크',
    theme: 'white',
    title: 'Ch.04 실습 코드 & 노트북 바로가기',
    notes: 'L1 노트북 3종, L2 INT8 PTQ 평가기, L3 프루닝 복구 트레이너 링크입니다.',
    build(el, A) {
      codeNavSlide(el, A, {
        kicker: 'CH.04 · CODE & NOTEBOOKS',
        heading: 'Ch.04 <span class="hb">프루닝·증류·양자화</span> GitHub 링크 허브',
        docPath: 'docs/ch04_pruning_distill_quant.md',
        readmePath: 'chapters/ch04_pruning_distill_quant/README.md',
        vizHref: 'viz/ch04_pruning_distill_quant.html',
        flowSteps: [
          { badge: 'L1-01', title: 'L1 프루닝', sub: 'Unstruct / Struct', tone: 'violet' },
          { badge: 'L1-02', title: '지식 증류', sub: 'Teacher → Student', tone: 'blue' },
          { badge: 'L1-03', title: '양자화 수학', sub: 'Scale · SQNR', tone: 'amber' },
          { badge: 'L2', title: 'PTQ INT8 평가', sub: 'qnnpack / fbgemm', tone: 'green' },
          { badge: 'L3', title: '복구 미세조정', sub: 'Recovery FT', tone: 'teal' },
        ],
        files: [
          { level: 'L1_intro', title: '01_magnitude_pruning', desc: 'L1 Unstructured/Structured 프루닝 및 희소성·크기 변화 측정', output: 'sparsity 리포트', links: [['ipynb', '.ipynb', 'chapters/ch04_pruning_distill_quant/L1_intro/01_magnitude_pruning.ipynb'], ['py', '.py', 'chapters/ch04_pruning_distill_quant/L1_intro/01_magnitude_pruning.py']] },
          { level: 'L1_intro', title: '02_knowledge_distillation', desc: 'Teacher→Student KL Divergence 손실 및 T/alpha 조합 학습', output: 'KD 비교표', links: [['ipynb', '.ipynb', 'chapters/ch04_pruning_distill_quant/L1_intro/02_knowledge_distillation.ipynb'], ['py', '.py', 'chapters/ch04_pruning_distill_quant/L1_intro/02_knowledge_distillation.py']] },
          { level: 'L1_intro', title: '03_quantization_math', desc: 'Symmetric vs Affine 양자화 스케일·영점·SQNR 오차 비교', output: '양자화 오차표', links: [['ipynb', '.ipynb', 'chapters/ch04_pruning_distill_quant/L1_intro/03_quantization_math.ipynb'], ['py', '.py', 'chapters/ch04_pruning_distill_quant/L1_intro/03_quantization_math.py']] },
          { level: 'L2_practice', title: 'ptq_int8_evaluator.py', desc: 'ARM/x86 엔진 자동 매칭 후 Dynamic/Static INT8 PTQ 평가', output: 'PTQ Before/After', links: [['l2', '.py', 'chapters/ch04_pruning_distill_quant/L2_practice/ptq_int8_evaluator.py']] },
          { level: 'L3_advanced', title: 'pruning_recovery_trainer.py', desc: '프루닝 적용 후 미세조정으로 정확도를 복구한 뒤 영구 반영', output: '복구 성능 리포트', links: [['l3', '.py', 'chapters/ch04_pruning_distill_quant/L3_advanced/pruning_recovery_trainer.py']] },
        ],
      });
    },
  });
})();
