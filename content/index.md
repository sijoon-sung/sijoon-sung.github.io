---
publish: true
title: Research Notes & Blog
description: 학습 · 프로젝트별 현황 · 연구 틀 · 블로그 · 배포를 한곳에서 관리하는 공간입니다.
---

개인 **CS 연구 · 학습 · 프로젝트 현황 · 블로그** 허브입니다.  
모든 영역과 이동 버튼이 이 홈페이지 안에 모여 있으며, 로컬(`localhost:8080`)에서는 우측 하단 **`배포 창`** 버튼으로 **GitHub Pages · Velog · Tistory**를 한 번에 배포할 수 있습니다.

## 한눈에 보기

| 영역 | 바로가기 | 세부 화면 |
|---|---|---|
| **📚 학습** | [[study/index\|학습 메인]] | [[study/cs-core/index\|CS 기초]] · [[study/math/index\|수학]] · [[study/ml-papers/index\|ML/AI 논문]] |
| **🧪 프로젝트** | [[projects/index\|프로젝트 전체]] | [[projects/project-1/index\|프로젝트 1]] · [[projects/project-2/index\|프로젝트 2]] · [[projects/project-3/index\|프로젝트 3]] |
| **📊 전체 현황** | [[status\|연구 현황]] | 진행 중 / 검증 중 / 보류 / 종결 요약표 |
| **🧭 연구 틀** | [[framework\|연구 프레임워크]] | 해외 CS/ML 원본 지침 & 템플릿 5개 |
| **📝 블로그** | [[posts/index\|블로그 글 모음]] | GitHub Pages · Velog · Tistory 동시 배포 글 |
| **🔗 GitHub** | [GitHub 저장소](https://github.com/sijoon-sung/sijoon-sung.github.io) | [Actions 배포 로그](https://github.com/sijoon-sung/sijoon-sung.github.io/actions) |

## 템플릿 안내 (새로 만들 때 복사 위치)

- **학습 정리** → `vault/templates/study.md` → `vault/publish/study/<분야>/`
- **논문 분석** → `vault/templates/paper.md` → `vault/publish/study/ml-papers/`
- **새 프로젝트 화면** → `vault/templates/project.md` → `vault/publish/projects/project-N/index.md`
- **실험 로그** → `vault/templates/experiment.md` → `vault/wiki/` 또는 프로젝트 폴더
- **블로그 글** → `vault/templates/post.md` → `vault/publish/posts/`

> [!tip] 공개 / 비공개 경계
> 로컬 볼트(`vault/`)의 `inbox/`, `.raw/`, `wiki/`는 **비공개**로 유지되며, `publish/` 아래에 `publish: true`로 표시된 문서만 이곳에 공개됩니다. 로컬 전용 **`배포 창`** 버튼은 공개 GitHub Pages에는 포함되지 않습니다.
