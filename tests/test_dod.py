"""learn_optimization_mlops Definition of Done (DoD) 자동 검증 테스트."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
CHAPTERS_DIR = REPO_ROOT / "chapters"
DOCS_DIR = REPO_ROOT / "docs"
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*(.*?)```", re.DOTALL)


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _iter_repo_text_files() -> list[Path]:
    skip_dirs = {".git", ".pytest_cache", "__pycache__"}
    skip_exts = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".pyc", ".db", ".onnx", ".pt"}
    files: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in skip_dirs or part.startswith("legacy_") for part in rel_parts):
            continue
        if path == REPO_ROOT / "tests" / "test_dod.py":
            continue
        if path.suffix.lower() in skip_exts:
            continue
        files.append(path)
    return files


def test_l1_intro_notebooks_one_to_one() -> None:
    """모든 L1_intro/*.py에 대응하는 .ipynb가 1:1 존재하고 L2/L3에는 .ipynb가 없어야 합니다."""
    l1_scripts = sorted(CHAPTERS_DIR.glob("ch*/L1_intro/*.py"))
    assert len(l1_scripts) == 14, f"Expected 14 L1_intro scripts, found {len(l1_scripts)}"
    for py_path in l1_scripts:
        assert py_path.with_suffix(".ipynb").exists(), f"Missing Jupytext notebook: {py_path}"

    for level in ("L2_practice", "L3_advanced"):
        unexpected = list(CHAPTERS_DIR.glob(f"ch*/{level}/*.ipynb"))
        assert not unexpected, f"Unexpected notebooks inside {level}: {unexpected}"


def test_all_chapter_and_subchapter_readmes_have_diagrams_and_tables() -> None:
    """허브·모든 챕터·모든 하위 챕터 README가 Mermaid 다이어그램과 표를 포함하는지 검증합니다."""
    required_readmes = [
        REPO_ROOT / "README.md",
        CHAPTERS_DIR / "README.md",
        DOCS_DIR / "README.md",
        REPO_ROOT / "shared" / "README.md",
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "etc" / "README.md",
    ]
    for ch_dir in sorted(CHAPTERS_DIR.glob("ch*")):
        if not ch_dir.is_dir():
            continue
        required_readmes.append(ch_dir / "README.md")
        for sub_dir in sorted(ch_dir.iterdir()):
            if sub_dir.is_dir() and sub_dir.name.startswith("L"):
                required_readmes.append(sub_dir / "README.md")

    errors: list[str] = []
    for path in required_readmes:
        if not path.exists():
            errors.append(f"MISSING: {path.relative_to(REPO_ROOT)}")
            continue
        text = path.read_text(encoding="utf-8")
        blocks = MERMAID_BLOCK_RE.findall(text)
        if not blocks:
            errors.append(f"NO MERMAID: {path.relative_to(REPO_ROOT)}")
        for blk in blocks:
            if "<br" in blk.lower() or "<b>" in blk.lower():
                errors.append(f"HTML IN MERMAID: {path.relative_to(REPO_ROOT)}")
        if "| :---" not in text and "| :---:" not in text and "|---" not in text:
            errors.append(f"NO TABLE: {path.relative_to(REPO_ROOT)}")

    assert not errors, "README diagram/table check failed:\n" + "\n".join(errors)


def test_root_readme_standard_sections_and_mermaid() -> None:
    """루트 README.md가 표준 4개 섹션과 2개 이상의 Mermaid 블록을 포함하는지 검증합니다."""
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    required_headings = [
        "## 1. 전체 학습 아키텍처",
        "## 2. 표준 디렉터리 구조 및 허브 문서",
        "## 3. 챕터별 교안 및 실습 코드 맵",
        "## 4. 설치 및 실행 가이드",
    ]
    for heading in required_headings:
        assert heading in text, f"Missing heading in README.md: {heading}"
    blocks = MERMAID_BLOCK_RE.findall(text)
    assert len(blocks) >= 2, f"Expected >= 2 Mermaid blocks in README.md, found {len(blocks)}"


def test_docs_and_readme_no_broken_relative_links() -> None:
    """핵심 Markdown 문서 내 깨진 내부 상대 경로 링크가 0건인지 검증합니다."""
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "data" / "README.md",
        REPO_ROOT / "etc" / "README.md",
        REPO_ROOT / "shared" / "README.md",
        *sorted(DOCS_DIR.glob("*.md")),
        *sorted(CHAPTERS_DIR.rglob("*.md")),
    ]
    md_files = [p for p in md_files if p.exists()]
    broken: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_no_anchor = target.split("#", 1)[0]
            if not target_no_anchor:
                continue
            if not (md_path.parent / target_no_anchor).resolve().exists():
                broken.append(f"{md_path.relative_to(REPO_ROOT)} -> {target}")

    assert not broken, "Broken relative links found:\n" + "\n".join(broken)


def test_no_forbidden_book_or_duration_tokens() -> None:
    """저장소 전체에서 Book N 표기, bookN 파일명, 교육 일수/시간 토큰이 0건인지 검증합니다."""
    book_re = re.compile(r"\bbook\s*[_-]?\s*[0-9]+\b", re.IGNORECASE)
    book_name_re = re.compile(r"book[0-9]", re.IGNORECASE)
    duration_tokens = ("48시간", "6일", "08:00:00", "(0.5h)", "일일 과제")

    hits: list[str] = []
    for path in _iter_repo_text_files():
        rel = path.relative_to(REPO_ROOT)
        if book_name_re.search(path.name):
            hits.append(f"FILENAME: {rel}")
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for match in book_re.finditer(text):
            hits.append(f"BOOK TOKEN in {rel}: {match.group(0)}")
        for tok in duration_tokens:
            if tok in text:
                hits.append(f"DURATION TOKEN in {rel}: {tok}")

    assert not hits, "Forbidden tokens/filenames found:\n" + "\n".join(hits)


def test_index_html_hero_card_standard() -> None:
    """docs/index.html 홈 소개 카드의 표준 문구를 검증합니다."""
    html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    sub_match = re.search(r'<p class="home-sub">(.*?)</p>', html, re.DOTALL)
    assert sub_match is not None, "Missing .home-sub in docs/index.html"
    assert "Part 1" not in sub_match.group(1), "Found 'Part 1' in .home-sub"

    assert ">선수 지식<" in html, "Missing '>선수 지식<' in docs/index.html"
    assert "초급자 선수 지식" not in html, "Found forbidden '초급자 선수 지식' in docs/index.html"
    assert "실행 환경" not in html, "Found forbidden '실행 환경' in docs/index.html"
    assert "실행 (" not in html, "Found forbidden '실행 (' in docs/index.html"


def test_fastapi_serving_endpoints() -> None:
    """Ch.6 FastAPI /health 및 /predict 엔드포인트와 드리프트 로깅 미들웨어를 검증합니다."""
    hello_mod = _load_module(
        "chapters/ch06_fastapi_docker_serving/L1_intro/01_fastapi_hello_infer.py",
        "ch06_hello_infer",
    )
    with TestClient(hello_mod.app) as client:
        assert client.get("/health").status_code == 200
        resp = client.post("/predict", json={"values": [0.1, 0.2, 0.3, 0.4]})
        assert resp.status_code == 200
        assert "predicted_class" in resp.json()

    srv_mod = _load_module(
        "chapters/ch06_fastapi_docker_serving/L2_practice/onnx_fastapi_server.py",
        "ch06_onnx_server",
    )
    with TestClient(srv_mod.app) as client:
        assert client.get("/health").status_code == 200
        resp = client.post("/predict", json={"features": [0.1] * (3 * 32 * 32)})
        assert resp.status_code == 200
        assert "x-inference-ms" in {k.lower() for k in resp.headers.keys()}

    drift_mod = _load_module(
        "chapters/ch06_fastapi_docker_serving/L3_advanced/drift_alert_middleware.py",
        "ch06_drift_mw",
    )
    with TestClient(drift_mod.app) as client:
        assert client.get("/health").status_code == 200
        resp = client.post("/predict", json={"features": [0.0] * (3 * 32 * 32)})
        assert resp.status_code == 200
        assert "confidence" in resp.json()


def test_cpu_fallback_smoke_all_chapters() -> None:
    """CUDA 없는 CPU 환경에서도 Ch.1~Ch.6 스크립트가 정상 스모크 실행되는지 검증합니다."""
    scripts = [
        "chapters/ch01_env_mlflow_setup/L1_intro/01_cuda_env_check.py",
        "chapters/ch01_env_mlflow_setup/L2_practice/env_diagnostics.py",
        "chapters/ch02_train_opt_regularization/L1_intro/01_optimizers_compare.py",
        "chapters/ch02_train_opt_regularization/L2_practice/optuna_hpo_runner.py",
        "chapters/ch03_gpu_amp_ddp_profiler/L1_intro/01_amp_mixed_precision.py",
        "chapters/ch03_gpu_amp_ddp_profiler/L2_practice/torch_profiler_diagnose.py",
        "chapters/ch04_pruning_distill_quant/L1_intro/01_magnitude_pruning.py",
        "chapters/ch04_pruning_distill_quant/L1_intro/03_quantization_math.py",
        "chapters/ch04_pruning_distill_quant/L2_practice/ptq_int8_evaluator.py",
        "chapters/ch05_onnx_trt_benchmark/L1_intro/01_export_to_onnx.py",
        "chapters/ch05_onnx_trt_benchmark/L1_intro/02_onnxruntime_infer.py",
        "chapters/ch05_onnx_trt_benchmark/L2_practice/inference_benchmark_suite.py",
        "chapters/ch06_fastapi_docker_serving/L2_practice/load_test_client.py",
    ]
    for rel in scripts:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, (
            f"Smoke failed: {rel}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )


def test_web_ppt_and_workflows_dod() -> None:
    """GitHub Pages Web PPT, 시각화 대시보드, GitHub Actions 워크플로우 및 링크 무결성을 검증합니다."""
    required_files = [
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / ".github" / "workflows" / "pages.yml",
        DOCS_DIR / ".nojekyll",
        DOCS_DIR / "index.html",
        DOCS_DIR / "prologue.html",
        DOCS_DIR / "lecture.html",
        DOCS_DIR / "presenter.html",
        DOCS_DIR / "engine.js",
        DOCS_DIR / "ui.js",
        DOCS_DIR / "deck.css",
        DOCS_DIR / "slides" / "00_manifest.js",
        DOCS_DIR / "slides" / "p_prologue.js",
        DOCS_DIR / "slides" / "s0_opening.js",
        DOCS_DIR / "slides" / "s1_part1.js",
        DOCS_DIR / "slides" / "s2_part2.js",
        DOCS_DIR / "slides" / "s3_part3.js",
        DOCS_DIR / "slides" / "s4_closing.js",
        DOCS_DIR / "viz" / "ch01_env_mlflow_setup.html",
        DOCS_DIR / "viz" / "ch02_train_opt_regularization.html",
        DOCS_DIR / "viz" / "ch03_gpu_amp_ddp_profiler.html",
        DOCS_DIR / "viz" / "ch04_pruning_distill_quant.html",
        DOCS_DIR / "viz" / "ch05_onnx_trt_benchmark.html",
        DOCS_DIR / "viz" / "ch06_fastapi_docker_serving.html",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required_files if not p.exists()]
    assert not missing, f"Missing Web PPT/workflow files: {missing}"

    # 1) No `develop` branch references in GitHub Actions workflows
    for wf in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        wf_text = wf.read_text(encoding="utf-8")
        assert not re.search(r"\bdevelop\b", wf_text), f"Found forbidden 'develop' branch in {wf}"

    # 2) Zero cartoons, exercises, Mermaid CDN/blocks, or foreignObject in Web PPT HTML/JS
    forbidden_patterns = [
        ("cartoon", re.compile(r"카툰|cartoon", re.IGNORECASE)),
        ("exercise", re.compile(r"실습\s*미션|모범\s*답안|buildLabSlide")),
        (
            "mermaid",
            re.compile(
                r'class=["\']mermaid["\']|mermaid\.min\.js|cdn\.jsdelivr\.net/npm/mermaid'
                r'|<pre\s+class="mermaid"'
            ),
        ),
        ("foreignObject", re.compile(r"<foreignObject\b", re.IGNORECASE)),
    ]
    ppt_assets = [
        *sorted(DOCS_DIR.glob("*.html")),
        *sorted(DOCS_DIR.glob("*.js")),
        *sorted((DOCS_DIR / "slides").glob("*.js")),
        *sorted((DOCS_DIR / "viz").glob("*.html")),
    ]
    content_errors: list[str] = []
    for p in ppt_assets:
        text = p.read_text(encoding="utf-8")
        for label, pat in forbidden_patterns:
            if pat.search(text):
                content_errors.append(f"{label} in {p.relative_to(REPO_ROOT)}")
    assert not content_errors, f"Forbidden Web PPT patterns found: {content_errors}"

    # 3) Every viz dashboard must contain inline <svg
    for viz_file in sorted((DOCS_DIR / "viz").glob("*.html")):
        assert "<svg" in viz_file.read_text(encoding="utf-8"), f"Missing inline <svg> in {viz_file}"

    # 4) Zero broken GitHub blob/tree links and local viz/html links in slides and portal
    gh_re = re.compile(
        r"https://github\.com/yojulab/learn_optimization_mlops/(?:blob|tree)/main/([^\s\"'<>`)]+)"
    )
    pill_path_re = re.compile(
        r"codeLinkPill\(\s*['\"](?:ipynb|py|l2|l3|doc|viz)['\"]\s*,"
        r"\s*['\"][^'\"]+['\"]\s*,\s*['\"]([^'\"]+)['\"]"
    )
    local_href_re = re.compile(r'(?:href|src)=["\']((?!https?://|mailto:|#|data:)[^"\'#]+)')
    broken: list[str] = []

    link_files = [
        DOCS_DIR / "index.html",
        DOCS_DIR / "prologue.html",
        DOCS_DIR / "lecture.html",
        *sorted((DOCS_DIR / "slides").glob("*.js")),
        *sorted((DOCS_DIR / "viz").glob("*.html")),
    ]
    for p in link_files:
        text = p.read_text(encoding="utf-8")
        for rel in gh_re.findall(text):
            if not (REPO_ROOT / rel).exists():
                broken.append(f"{p.relative_to(REPO_ROOT)} -> GitHub:{rel}")
        for rel in pill_path_re.findall(text):
            if rel.startswith("http"):
                continue
            if rel.startswith("viz/"):
                if not (DOCS_DIR / rel).exists():
                    broken.append(f"{p.relative_to(REPO_ROOT)} -> docs/{rel}")
            elif not (REPO_ROOT / rel).exists():
                broken.append(f"{p.relative_to(REPO_ROOT)} -> repo:{rel}")
        if p.suffix == ".html":
            for rel in local_href_re.findall(text):
                if not (p.parent / rel.split("?", 1)[0]).resolve().exists():
                    broken.append(f"{p.relative_to(REPO_ROOT)} -> local:{rel}")

    assert not broken, "Broken Web PPT links found:\n" + "\n".join(broken)
