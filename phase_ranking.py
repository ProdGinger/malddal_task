"""각질·거리 집중 구간 가중치와 스킬 랭킹 계산.

- 각 스킬은 초반/중반/종반 발동 분포(합 100%)를 가진다.
- 각질과 거리 조건은 각각 구간별 가중치(합 1.0)를 가진다.
- 두 가중치를 합산·정규화한 뒤, 스킬의 구간 분포와 가중 합산해 순위를 계산한다.

Streamlit에 의존하지 않는 순수 로직 모듈이라 테스트에서 바로 사용할 수 있다.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

PHASES: tuple[str, str, str] = ("초반", "중반", "종반")

# 각 프로필의 합은 1.0
STYLE_PHASE_WEIGHTS: dict[str, dict[str, float]] = {
    "도주": {"초반": 0.50, "중반": 0.50, "종반": 0.00},
    "선행": {"초반": 0.00, "중반": 0.40, "종반": 0.60},
    "선입": {"초반": 0.00, "중반": 0.00, "종반": 1.00},
    "추입": {"초반": 0.00, "중반": 0.00, "종반": 1.00},
}

DISTANCE_PHASE_WEIGHTS: dict[str, dict[str, float]] = {
    "단거리": {"초반": 0.60, "중반": 0.00, "종반": 0.40},
    "마일": {"초반": 0.60, "중반": 0.00, "종반": 0.40},
    "중거리": {"초반": 0.00, "중반": 0.50, "종반": 0.50},
    "장거리": {"초반": 0.00, "중반": 0.50, "종반": 0.50},
}

# 테스트/예시용 샘플 스킬 데이터
SAMPLE_SKILLS: list[dict[str, Any]] = [
    {"name": "초반 돌파", "phases": {"초반": 70.0, "중반": 20.0, "종반": 10.0}},
    {"name": "중반 지배", "phases": {"초반": 10.0, "중반": 80.0, "종반": 10.0}},
    {"name": "종반 스퍼트", "phases": {"초반": 0.0, "중반": 10.0, "종반": 90.0}},
    {"name": "균형형", "phases": {"초반": 34.0, "중반": 33.0, "종반": 33.0}},
    {"name": "중후반형", "phases": {"초반": 5.0, "중반": 45.0, "종반": 50.0}},
]


def _fallback_weights() -> dict[str, float]:
    return {"초반": 0.0, "중반": 0.5, "종반": 0.5}


def combine_phase_weights(
    selected_style: str,
    distance_class: str,
) -> dict[str, float]:
    """각질 가중치와 거리 가중치를 합산한 뒤 합이 1.0이 되도록 정규화한다."""
    style = STYLE_PHASE_WEIGHTS.get(selected_style, _fallback_weights())
    dist = DISTANCE_PHASE_WEIGHTS.get(distance_class, _fallback_weights())
    summed = {
        phase: float(style.get(phase, 0.0)) + float(dist.get(phase, 0.0))
        for phase in PHASES
    }
    total = sum(summed.values()) or 1.0
    return {phase: summed[phase] / total for phase in PHASES}


def emphasis_score(
    phases: Mapping[str, float],
    weights: Mapping[str, float],
) -> float:
    """
    스킬의 초/중/종반 비중에 가중치를 곱해 합산한다.
    가장 높은 가중치 구간이 100%가 되도록 정규화해 0~100 값을 반환한다.
    """
    max_weight = max((float(w) for w in weights.values()), default=0.0) or 1.0
    raw = sum(
        float(phases.get(phase, 0.0)) * float(weights.get(phase, 0.0))
        for phase in PHASES
    )
    return raw / max_weight


def rank_skills(
    skills: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """샘플/일반 스킬 목록을 집중 구간 합산 비중 내림차순으로 정렬한다."""
    emphasized = [phase for phase in PHASES if float(weights.get(phase, 0.0)) > 0]
    rows: list[dict[str, Any]] = []
    for skill in skills:
        phases = skill.get("phases") or {}
        phase_map = {phase: float(phases.get(phase, 0.0)) for phase in PHASES}
        score = emphasis_score(phase_map, weights)
        balance = min(
            (phase_map[p] for p in emphasized),
            default=0.0,
        )
        rows.append(
            {
                "name": str(skill.get("name", "")),
                "score": score,
                "balance": balance,
                "phases": phase_map,
            }
        )
    rows.sort(key=lambda row: (-row["score"], -row["balance"]))
    return rows[:top_n]


def rank_dataframe(
    df: pd.DataFrame,
    weights: Mapping[str, float],
    top_n: int = 10,
) -> pd.DataFrame:
    """DataFrame(초반/중반/종반 컬럼)에 가중 합산 점수를 붙여 상위 top_n을 반환한다."""
    if df.empty:
        return df

    early = pd.to_numeric(df["초반"], errors="coerce").fillna(0.0).astype(float)
    mid = pd.to_numeric(df["중반"], errors="coerce").fillna(0.0).astype(float)
    final = pd.to_numeric(df["종반"], errors="coerce").fillna(0.0).astype(float)
    max_weight = max((float(w) for w in weights.values()), default=0.0) or 1.0
    score = (
        early * float(weights.get("초반", 0.0))
        + mid * float(weights.get("중반", 0.0))
        + final * float(weights.get("종반", 0.0))
    ) / max_weight

    emphasized = [phase for phase in PHASES if float(weights.get(phase, 0.0)) > 0]
    if emphasized:
        balance = pd.concat(
            [early if p == "초반" else mid if p == "중반" else final for p in emphasized],
            axis=1,
        ).min(axis=1)
    else:
        balance = pd.Series(0.0, index=df.index)

    return (
        df.assign(_emphasis_score=score, _balance=balance)
        .sort_values(["_emphasis_score", "_balance"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )
