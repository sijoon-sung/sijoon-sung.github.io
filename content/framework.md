---
publish: true
title: 연구 프레임워크 & AI 협업 틀
description: 해외 CS/ML 연구 원본 지침을 핵심만 압축한 워크플로우
---

임의로 지어낸 규칙 없이, 해외 CS/ML 연구계 원본 저장소에서 **핵심 원칙만 1페이지(`AGENTS.md`)**로 압축해 사용합니다.

## 기반 원본 저장소

- **지식베이스 / 근거 원장**: [`AgriciDaniel/claude-obsidian`](https://github.com/AgriciDaniel/claude-obsidian) (핵심 스킬 5개만 활성: `wiki` · `wiki-ingest` · `wiki-query` · `wiki-lint` · `think`)
- **코딩·사고 4원칙**: [`multica-ai/andrej-karpathy-skills`](https://github.com/multica-ai/andrej-karpathy-skills)
- **ML 실험 루프 (`program.md`)**: [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch)
- **연구 에이전트 21법칙 · 검증 사다리 · 이론/증명**: [`pedrohcgs/claude-code-my-workflow`](https://github.com/pedrohcgs/claude-code-my-workflow)
- **7대 AI 연구 실패 모드** (*Nature* 2026 Lu et al.): [`Imbad0202/academic-research-skills`](https://github.com/Imbad0202/academic-research-skills)
- **인식론적 엄밀성 심사 (D1–D6)**: [`Orchestra-Research/AI-Research-SKILLs`](https://github.com/Orchestra-Research/AI-Research-SKILLs)
- **웹 블로그 / 배포**: [`jackyzha0/quartz`](https://github.com/jackyzha0/quartz) · [`seongwon030/velog_mcp`](https://github.com/seongwon030/velog_mcp) · [`jangsejong/tistory-mcp`](https://github.com/jangsejong/tistory-mcp)

## 체계적 템플릿 5개 (`vault/templates/`)

| 템플릿 | 복사 위치 | 용도 |
|---|---|---|
| `study.md` | `vault/publish/study/<분야>/` | 학습 정리 (개념 · 수식 · 예제 · 복습 질문) |
| `paper.md` | `vault/publish/study/ml-papers/` | 논문 정밀 분석 (가정 · 수치 · 빈자리) |
| `project.md` | `vault/publish/projects/project-N/index.md` | 새 프로젝트 전용 화면 추가 |
| `experiment.md` | `vault/wiki/` 또는 프로젝트 폴더 | 실험 기록 (`program.md` + 7대 실패 모드 체크) |
| `post.md` | `vault/publish/posts/` | GitHub Pages · Velog · Tistory 동시 배포 글 |
