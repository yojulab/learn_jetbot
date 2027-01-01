# 레거시 보관 디렉터리 (`etc/`)

Book 4 표준 명세(`learn_optimization_mlops`) 재편 이전의 JetBot 실습 노트북, 챕터, 공유 유틸리티, 데이터를 유실 없이 보관합니다.

```mermaid
flowchart LR
    OLD["기존 learn_jetbot"] --> LJ["legacy_jetbot/"]
    OLD --> LC["legacy_chapters/"]
    OLD --> LS["legacy_shared/"]
    OLD --> LD["legacy_datas/"]
```

| 경로 | 보관 내용 |
| :--- | :--- |
| `legacy_jetbot/` | 기존 `basic_motion/`, `collision_avoidance/`, `object_following/`, `road_following/`, `teleoperation/` |
| `legacy_chapters/` | 재편 이전 `ch01_classic_*` ~ `ch04_modern_*` |
| `legacy_shared/` | 기존 `env_config.py`, `lecture_data.py` |
| `legacy_datas/` | 기존 `calib/`, `models/`, `workloads/` |
