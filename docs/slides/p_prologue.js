(function () {
  const { h } = DECK;
  const { title, card, chip, abbr, codeLinkPill, diagramCard } = UI;

  const REPO_URL = 'https://github.com/yojulab/learn_optimization_mlops';

  DECK.part('prologue', 'Prologue · 입문 오리엔테이션 (4장)', '#2F6BFF');

  DECK.slide({
    id: 'prologue-profile',
    part: 'prologue',
    chap: '강사 소개 & 과정 안내',
    theme: 'paper',
    title: "Let's AX. — 오상훈 대표 프로필 & 초급자 수강 가이드",
    notes: '강사 소개와 함께 Python·PyTorch 기초만 알고 있어도 학습 최적화, 경량화, ONNX 가속, FastAPI 서빙까지 차근차근 따라올 수 있는 구성을 안내합니다.',
    build(el, A) {
      const T = title(el, "LET'S AX. · OPTIMIZATION & MLOPS ORIENTATION", '오상훈 대표 <span class="hb">프로필 &amp; 초급자 수강 가이드</span>', { y: 44 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const left = card(el, { x: 100, y: 185, w: 500, h: 735, pad: 18 });
      left.innerHTML = `<div style="width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:#F6EFE4;border-radius:18px;overflow:hidden;border:1.5px solid var(--ln)">
        <img src="assets/profile_ohsanghun.jpg" alt="오상훈 대표 프로필 이미지" style="width:100%;height:100%;object-fit:contain;display:block">
      </div>`;
      A(left, 'up', 0.1, { dur: 0.42 });

      const right = card(el, { x: 630, y: 185, w: 1190, h: 735, pad: 26 });
      right.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:18px;padding-bottom:16px;border-bottom:1.5px solid var(--ln);flex-wrap:wrap">
          <div>
            <div class="link-group">
              <span class="chip" style="background:var(--blue-l);color:var(--blue-d)">Tech-driven Business Architect</span>
              ${codeLinkPill('doc', 'GitHub 저장소', REPO_URL)}
              ${codeLinkPill('doc', 'Docker 가이드', 'dockers/README.md')}
            </div>
            <div class="h3" style="margin-top:10px">오상훈 대표 <span class="b2" style="font-weight:600">· 22년 차 SI 아키텍트 &amp; AI 실전 강사</span></div>
          </div>
          <div style="display:flex;gap:12px;flex:none">
            <a href="https://www.linkedin.com/in/oh-sanghun-5a5b11b9/" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit;background:#F6F8FC;border:1.5px solid var(--ln);border-radius:14px;padding:8px 12px;text-align:center">
              <img src="assets/qr_linkedin.svg" alt="LinkedIn QR 코드" style="width:88px;height:88px;display:block;margin:0 auto">
              <div class="cap" style="margin-top:4px;font-size:14px;color:var(--blue-d)">LinkedIn</div>
            </a>
            <a href="https://www.facebook.com/otter.oh" target="_blank" rel="noopener noreferrer" style="text-decoration:none;color:inherit;background:#F6F8FC;border:1.5px solid var(--ln);border-radius:14px;padding:8px 12px;text-align:center">
              <img src="assets/qr_facebook.svg" alt="Facebook QR 코드" style="width:88px;height:88px;display:block;margin:0 auto">
              <div class="cap" style="margin-top:4px;font-size:14px;color:var(--blue-d)">Facebook</div>
            </a>
          </div>
        </div>
        <div class="h4" style="margin:14px 0 10px">주요 경력 &amp; 이 웹 PPT의 3가지 특징</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="강사 경력 및 강의 특징 표">
          <table class="tbl tbl-sm">
            <thead><tr><th scope="col" style="width:220px">구분</th><th scope="col">핵심 내용</th></tr></thead>
            <tbody>
              <tr><th scope="row">엔터프라이즈 SI</th><td>22년 차 대형 SI 프로젝트 리드 (Samsung, SK, LG 등) 및 아키텍처 설계</td></tr>
              <tr><th scope="row">실전 교육 PM</th><td>AI 전문 교육 PM · 누적 <b>7,000시간+</b> 강의 및 기업 AX 컨설팅</td></tr>
              <tr><th scope="row">선수 지식</th><td><b>Python 기초</b> · <b>PyTorch 학습 루프 기초</b> (수식 유도보다 Before/After 수치 비교 중심)</td></tr>
              <tr><th scope="row">PPT 구성 원칙</th><td><b>연습문제 없음</b> · 긴 코드 대신 <b>GitHub 링크</b>로 대체 · <b>다이어그램과 표</b> 중심</td></tr>
              <tr><th scope="row">실행 환경</th><td>GPU 서버가 없어도 <b>CPU 자동 폴백</b>과 Docker 서빙 컨테이너로 전 챕터 재현</td></tr>
            </tbody>
          </table>
        </div>`;
      A(right, 'up', 0.18, { dur: 0.42 });

      abbr(el, [['AX', 'AI Transformation'], ['SI', 'System Integration'], ['MLOps', 'Machine Learning Operations']]);
    },
  });

  DECK.slide({
    id: 'prologue-why-opt',
    part: 'prologue',
    chap: '왜 최적화·서빙이 먼저인가?',
    theme: 'night',
    dots: true,
    title: '무거운 FP32 모델 그대로 배포 = 운영 장애 & 비용 폭탄 (단축키 A로 공개)',
    notes: '정확도만 높인 무거운 FP32 모델을 최적화와 벤치마크 없이 그대로 API 서버에 올리면 메모리 부족(OOM)과 지연시간 폭증 장애가 납니다. A 키 또는 클릭으로 결과를 공개합니다.',
    build(el, A) {
      const box = h('div', 'abs', el);
      box.style.cssText = 'left:80px;top:210px;width:1760px;text-align:center';
      chip(box, 'PRESS [A] TO REVEAL', { bg: 'rgba(75,227,166,.16)', fg: '#4BE3A6' });

      const eq = h('div', 'prob-eq', box,
        '<span>무거운 FP32 모델</span>' +
        '<span class="prob-op-wrap"><span class="prob-op-top">그대로 운영 배포</span><span class="prob-op">=</span></span>' +
        '<button type="button" class="prob-reveal" data-revealed="false" aria-pressed="false" aria-label="핵심 결과 공개 토글"><span class="prob-word">OOM · 지연시간 폭증 장애</span><span class="prob-mask">? (Press A)</span></button>');
      const btn = eq.querySelector('.prob-reveal');
      btn.addEventListener('click', () => {
        const nextState = btn.getAttribute('data-revealed') !== 'true';
        btn.setAttribute('data-revealed', String(nextState));
        btn.setAttribute('aria-pressed', String(nextState));
      });

      h('div', 'b1', box, '실무 AI 모델은 <b>"학습 정확도"</b>만큼 <b>"응답 속도(p95) · 메모리(VRAM) · 운영 재현성"</b>이 중요합니다.<br><b>학습 → 가속·경량화 → ONNX 변환 → FastAPI 서빙</b> 6단계로 운영 가능한 모델을 완성합니다.').style.cssText = 'margin-top:46px;color:#AEB8D3;line-height:1.6';
      A(box, 'up', 0.08, { dur: 0.42 });

      abbr(el, [['FP32', '32-bit Floating Point'], ['OOM', 'Out Of Memory'], ['p95', '95th Percentile Latency']]);
    },
  });

  DECK.slide({
    id: 'prologue-principles',
    part: 'prologue',
    chap: '4대 안전 원칙',
    theme: 'paper',
    title: '초급자가 꼭 지키는 최적화·서빙 4대 안전 원칙',
    notes: 'GPU 하드코딩, 계측 없는 튜닝, 검증 없는 변환, 모니터링 없는 배포를 피하는 4가지 안전 원칙을 정리합니다.',
    build(el, A) {
      const T = title(el, 'PROLOGUE · 4 SAFETY RULES', '초급자가 꼭 지키는 <span class="hl">최적화·서빙 4대 안전 원칙</span>', { y: 48 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const diag = diagramCard(el, {
        x: 100, y: 202, w: 1720, h: 230, pad: 18,
        svg: UI.chainSvg([
          { badge: '원칙 1', title: 'CPU 자동 폴백', sub: 'get_device("auto") 필수', tone: 'blue' },
          { badge: '원칙 2', title: '재현·실험 추적', sub: 'Seed + MLflow SQLite', tone: 'green' },
          { badge: '원칙 3', title: 'Before/After 계측', sub: 'p50·p95·크기·정확도', tone: 'amber' },
          { badge: '원칙 4', title: '수치 정합성 검증', sub: 'np.allclose() · Health', tone: 'violet' },
        ], { boxH: 112, gap: 60 }),
        boxH: 192,
      });
      A(diag, 'up', 0.08, { dur: 0.4 });

      const tbl = card(el, { x: 100, y: 454, w: 1720, h: 452, pad: 24 });
      tbl.innerHTML = `<div class="table-wrapper" tabindex="0" role="region" aria-label="최적화 4대 안전 원칙 상세 표">
        <table class="tbl tbl-sm">
          <thead>
            <tr><th scope="col" style="width:130px">원칙</th><th scope="col" style="width:320px">자주 하는 초급자 실수</th><th scope="col">안전한 해결 방법 (이 저장소 표준)</th><th scope="col" style="width:200px">적용 위치</th></tr>
          </thead>
          <tbody>
            <tr><th scope="row">원칙 1</th><td><code>device="cuda"</code> 고정 → 노트북·CI 중단</td><td><code>get_device("auto")</code> · <code>get_quant_engine()</code> 폴백 (단, GPU 실측 별도)</td><td>Ch.01 ~ Ch.06</td></tr>
            <tr><th scope="row">원칙 2</th><td>시드·커밋 누락 → 수치 재현·감사 불가</td><td><code>sqlite:///</code> MLflow + <code>set_seed()</code>·Git SHA 태그 (운영엔 원격 DB)</td><td>Ch.01 · Ch.02</td></tr>
            <tr><th scope="row">원칙 3</th><td>감 기반 튜닝 → 효과·회귀 판단 불명확</td><td><code>save_benchmark_report()</code>로 Before/After p95·크기·정확도 정량화</td><td>Ch.03 ~ Ch.05</td></tr>
            <tr><th scope="row">원칙 4</th><td>변환 오차·분포 변화 방치 → 조용한 오판</td><td><code>np.allclose()</code> + <code>/health</code>·드리프트 로깅 (재학습 자동화 확장 필요)</td><td>Ch.05 · Ch.06</td></tr>
          </tbody>
        </table>
      </div>`;
      A(tbl, 'up', 0.16, { dur: 0.42 });

      abbr(el, [['VRAM', 'Video RAM (GPU 메모리)'], ['FPS', 'Frames Per Second'], ['URI', 'Uniform Resource Identifier']]);
    },
  });

  DECK.slide({
    id: 'prologue-samples',
    part: 'prologue',
    chap: '공통 유틸 & Docker 환경',
    theme: 'white',
    title: '전 챕터를 지탱하는 shared/ 공통 유틸과 Docker 서빙 환경',
    notes: '복잡한 반복 코드를 줄이고 모든 챕터가 동일한 기준(시간·크기·메모리)으로 측정되도록 shared/ 유틸과 dockers/ 환경을 분리해 두었습니다.',
    build(el, A) {
      const T = title(el, 'PROLOGUE · SHARED UTILS & DOCKER', '어디서나 재현되는 <span class="hb">공통 유틸(shared/) &amp; Docker 환경</span>', { y: 46 });
      A(T.t, 'up', 0, { dur: 0.4 });

      const left = diagramCard(el, {
        x: 100, y: 196, w: 760, h: 618, pad: 20,
        title: '공통 모듈 & 실행 환경 연결 구조',
        badge: 'CPU / GPU 공용',
        svg: UI.branchSvg({
          source: { badge: 'CORE', title: 'shared/config.py', sub: 'device · seed · MLflow', tone: 'slate' },
          rowH: 96,
          rowGap: 20,
          curveW: 54,
          ariaLabel: 'shared/config.py에서 4개 공통 모듈 및 Docker 환경으로 연결되는 다이어그램',
          branches: [
            { edge: '더미 모델', title: 'dummy_model.py', sub: '경량 CNN · 합성 텐서', tone: 'blue' },
            { edge: '성능 계측', title: 'benchmark_utils.py', sub: 'p50/p95 · RSS · JSON/MD', tone: 'green' },
            { edge: 'CPU 서빙', title: 'Dockerfile.cpu', sub: '로컬·CI 테스트 컨테이너', tone: 'amber' },
            { edge: 'GPU 서빙', title: 'Dockerfile.gpu', sub: 'CUDA 추론 서버 컨테이너', tone: 'violet' },
          ],
        }),
        boxH: 520,
      });
      A(left, 'up', 0.1, { dur: 0.42 });

      const right = card(el, { x: 890, y: 196, w: 930, h: 618, pad: 24 });
      right.innerHTML = `
        <div class="h4" style="margin-bottom:12px">공통 유틸리티 &amp; Docker 파일 안내</div>
        <div class="table-wrapper" tabindex="0" role="region" aria-label="공통 유틸리티 및 Docker 파일 표">
          <table class="tbl tbl-sm">
            <thead>
              <tr><th scope="col" style="width:230px">파일 / 폴더</th><th scope="col">역할 (초급자 설명)</th><th scope="col" style="width:150px">GitHub</th></tr>
            </thead>
            <tbody>
              <tr><th scope="row">shared/config.py</th><td>CUDA·양자화 엔진·SQLite URI 일원화로 환경 불일치 실패 해결 (대규모 팀엔 원격 DB)</td><td>${codeLinkPill('py', '열기', 'shared/config.py')}</td></tr>
              <tr><th scope="row">shared/dummy_model.py</th><td>외부 데이터 다운로드 장애 없이 경량 CNN·합성 텐서로 공정한 A/B 비교 보장</td><td>${codeLinkPill('py', '열기', 'shared/dummy_model.py')}</td></tr>
              <tr><th scope="row">shared/benchmark_utils.py</th><td>스크립트별 측정 편차 제거 — p50/p95·FPS·용량·RSS 동일 기준 자동 리포트</td><td>${codeLinkPill('py', '열기', 'shared/benchmark_utils.py')}</td></tr>
              <tr><th scope="row">dockers/docker-compose.serving.yml</th><td>로컬·서버 패키지 충돌 해소 — FastAPI ONNX 추론 컨테이너 단독 기동</td><td>${codeLinkPill('doc', '열기', 'dockers/docker-compose.serving.yml')}</td></tr>
              <tr><th scope="row">dockers/README.md</th><td>CPU/GPU Dockerfile 선택법 정리 (실운영엔 경량 멀티스테이지 이미지 권장)</td><td>${codeLinkPill('doc', '가이드', 'dockers/README.md')}</td></tr>
            </tbody>
          </table>
        </div>
        <div class="link-group" style="margin-top:16px">
          ${codeLinkPill('doc', 'shared/ README', 'shared/README.md')}
          ${codeLinkPill('doc', 'data/ README', 'data/README.md')}
          ${codeLinkPill('doc', '저장소 루트 README', 'README.md')}
        </div>`;
      A(right, 'up', 0.18, { dur: 0.42 });

      const kc = h('div', 'key-callout', el, `<span class="kc-badge">권장 순서</span><span>로컬/Colab에서는 <code>--dry-run</code> CPU 폴백으로 구조를 익힌 뒤, Docker 서빙 컨테이너로 실제 API 응답을 확인하세요.</span>`);
      A(kc, 'up', 0.26, { dur: 0.4 });
      abbr(el, [['CNN', 'Convolutional Neural Network'], ['RSS', 'Resident Set Size (프로세스 메모리)']]);
    },
  });
})();
