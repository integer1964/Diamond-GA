# Diamond-GA

## 트리 탐색 알고리즘과 Rolling Horizon Genetic Algorithm을 통한 다이아몬드 게임 대결 프로그램 개발

본 저장소는 합법수가 동적으로 변화하는 다이아몬드 게임에서 유전 알고리즘을 활용한 계획 탐색의 효과를 분석하기 위해 사용한 주요 소스 코드와 모델 설정을 포함한다. 소스 코드는 전부 LLM을 통해 작성하였다.

73칸 말판의 2인 다이아몬드 게임을 대상으로 Rolling Horizon Coevolutionary Algorithm(RHCA)을 구현하고, 이동 표현 방식, 유전적 후보 생성, 상대 응수 평가 및 계획 탐색 성능을 비교하였다.

## Directory Structure

| Directory | Description |
|---|---|
| `include/diamond_star/` | C++ 헤더 파일 및 자료형 정의 |
| `src/` | 게임 규칙, 평가함수 및 탐색 알고리즘 구현 |
| `models/` | 실험에 사용한 모델 설정 및 평가 가중치 |
| `experiments/` | 실험별 주요 구현 및 통계 분석 코드 |

## Experiments

| Directory | Description |
|---|---|
| `01_matches/` | 이동 표현 및 후보 생성 방식, 추가 응수 평가 비교 |
| `02_plan_search/` | 제한 계획 공간에서의 탐색 성능 비교 |
| `03_inheritance/` | 유전 정보의 상속 및 재계획 효과 분석 |
| `04_first_action/` | 첫 행동 선택 및 후속 성과 비교 |
| `05_replanning/` | 재계획 기반 대국 및 평가함수 비교 |

## Models

- `genetic.rhca`: 유전 방식(G)의 기본 탐색 설정 및 평가 가중치
- `resample.rhca`: 재추출 방식(R)의 기본 탐색 설정 및 평가 가중치
- `priors.json`: 제한 계획 실험에 사용한 기준 응수 정책의 가중치

## Languages

- C++
- Python

## Note

본 저장소는 연구에서 사용한 주요 알고리즘의 구현과 실험 방법을 공개하기 위한 자료이다. 전체 실험 원자료, 실행 환경 및 일부 실험 관리 코드는 포함하지 않으며, 일부 분석 코드는 연구 방법을 확인할 수 있도록 핵심 부분을 발췌하였다.
