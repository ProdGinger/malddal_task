"""phase_ranking 데이터 모델·샘플 데이터·랭킹 로직 테스트."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# `python tests/test_phase_ranking.py`로도 실행할 수 있도록 프로젝트 루트를 추가
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase_ranking import (
    DISTANCE_PHASE_WEIGHTS,
    PHASES,
    SAMPLE_SKILLS,
    STYLE_PHASE_WEIGHTS,
    combine_phase_weights,
    emphasis_score,
    rank_dataframe,
    rank_skills,
)


def test_profile_weights_sum_to_one() -> None:
    for profile in (*STYLE_PHASE_WEIGHTS.values(), *DISTANCE_PHASE_WEIGHTS.values()):
        assert abs(sum(profile.values()) - 1.0) < 1e-9


def test_combine_doju_janggeori() -> None:
    weights = combine_phase_weights("도주", "장거리")
    assert abs(weights["초반"] - 0.25) < 1e-9
    assert abs(weights["중반"] - 0.50) < 1e-9
    assert abs(weights["종반"] - 0.25) < 1e-9
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_combine_seonhaeng_junggeori() -> None:
    weights = combine_phase_weights("선행", "중거리")
    assert abs(weights["초반"] - 0.00) < 1e-9
    assert abs(weights["중반"] - 0.45) < 1e-9
    assert abs(weights["종반"] - 0.55) < 1e-9


def test_combine_chuip_dangeori() -> None:
    weights = combine_phase_weights("추입", "단거리")
    assert abs(weights["초반"] - 0.30) < 1e-9
    assert abs(weights["중반"] - 0.00) < 1e-9
    assert abs(weights["종반"] - 0.70) < 1e-9


def test_emphasis_score_max_phase_is_100() -> None:
    weights = combine_phase_weights("도주", "장거리")
    assert abs(emphasis_score({"초반": 0, "중반": 100, "종반": 0}, weights) - 100.0) < 1e-9


def test_sample_ranking_order() -> None:
    weights = combine_phase_weights("도주", "장거리")
    ranked = rank_skills(SAMPLE_SKILLS, weights, top_n=5)
    assert [row["name"] for row in ranked] == [
        "중반 지배",
        "중후반형",
        "균형형",
        "초반 돌파",
        "종반 스퍼트",
    ]
    assert [round(row["score"], 1) for row in ranked] == [90.0, 72.5, 66.5, 60.0, 55.0]


def test_sample_ranking_top_n() -> None:
    weights = combine_phase_weights("선행", "중거리")
    ranked = rank_skills(SAMPLE_SKILLS, weights, top_n=3)
    assert len(ranked) == 3
    scores = [row["score"] for row in ranked]
    assert scores == sorted(scores, reverse=True)


def test_rank_dataframe() -> None:
    df = pd.DataFrame(
        [
            {"스킬명": row["name"], **row["phases"]}
            for row in SAMPLE_SKILLS
        ]
    )
    weights = combine_phase_weights("도주", "장거리")
    ranked = rank_dataframe(df, weights, top_n=3)
    assert len(ranked) == 3
    assert "_emphasis_score" in ranked.columns
    assert ranked["스킬명"].tolist() == ["중반 지배", "중후반형", "균형형"]
    assert ranked["_emphasis_score"].is_monotonic_decreasing


def test_all_phases_present() -> None:
    assert PHASES == ("초반", "중반", "종반")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL_PHASE_RANKING_TESTS_PASSED")
