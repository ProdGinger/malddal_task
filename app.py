"""
우마무스메 승률 최적화 대시보드
=================================
전 코스(121개) × 레이스 모드(챔피언스 미팅 / LOH) × 4개 각질 범용 전략 엔진

- 121개 코스(코스DB·코스구간)와 레이스 모드에 따라 내부 가중치를 은닉형으로 자동 보정
- 4개 작전(도주/선행/선입/추입) 2×2 버튼 필터로 캐릭터 조합과 스킬 추천을 동시 연동
- 공용 스킬을 레어 / 일반으로 완전 분리하고 캐릭터 고유·진화와 독립 추천
- 10_카드시트.csv 연동: [각질/마장] 태그 반영 및 스킬 호버 시 '획득 가능한 카드 보기' → 클릭 시 카드 이미지 갤러리 모달 표시

실행:
    streamlit run app.py
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from phase_ranking import (
    PHASES,
    combine_phase_weights,
    rank_dataframe,
)

# Plotly 기본 템플릿을 전역으로 1회만 지정 → 매 Figure마다 템플릿을 깊은 복사하지 않아 렌더링이 빨라집니다.
pio.templates.default = "plotly_white"

# -----------------------------------------------------------------------------
# 0. 페이지 설정 및 상수
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="우마무스메 승률 최적화 대시보드",
    page_icon="🏇",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent

F_COMBO = "우마무스메 정보 - 03_선택조합.csv"
F_COURSE = "우마무스메 정보 - 04_코스DB.csv"
F_SECTION = "우마무스메 정보 - 05_코스구간.csv"
F_DIST = "우마무스메 정보 - 07_거리별발동.csv"
F_COURSE_SKILL = "우마무스메 정보 - 06_스킬별코스.csv"
F_SKILL = "우마무스메 정보 - 01_총스킬DB.csv"
F_CHARSKILL = "우마무스메 정보 - 02_캐릭터스킬.csv"
F_CARD = "우마무스메 정보 - 10_카드시트.csv"

REQUIRED_FILES = [F_COMBO, F_COURSE, F_SECTION, F_DIST, F_SKILL]

MODE_CM = "챔피언스 미팅 (1위 집중)"
MODE_LOH = "리그 오브 히어로즈 (안정적 1~3위)"
MODE_SHORT = {MODE_CM: "챔피언스 미팅", MODE_LOH: "LOH"}

STYLES = ["도주", "선행", "선입", "추입"]
DIST_CLASSES = ["단거리", "마일", "중거리", "장거리"]
SURFACES = ["잔디", "더트"]
SEASONS = ["봄", "여름", "가을", "겨울"]
WEATHERS = ["맑음", "흐림", "비", "눈"]
GROUNDS = ["양호", "다습", "포화", "불량"]
# PHASES는 phase_ranking 모듈에서 import (초반/중반/종반)

# 경기장별 기본 회전 방향 (니가타 잔디 1000m = 코스ID 10301은 '직선')
CLOCKWISE_VENUES = {"삿포로", "하코다테", "후쿠시마", "나카야마", "교토", "한신", "고쿠라", "오이", "롱샹"}
LOCAL_DIRT_VENUES = {"오이", "가와사키", "후나바시", "모리오카"}


def get_course_direction(course_id: int, venue: str) -> str:
    if int(course_id) == 10301:
        return "직선"
    return "시계(우)" if venue in CLOCKWISE_VENUES else "반시계(좌)"

PHASE_COLORS = {"초반": "#54A24B", "중반": "#4C78A8", "종반": "#E45756"}

CLASS_COLORS = {
    "종반형": "#E45756",
    "중반형": "#4C78A8",
    "복합형": "#B279A2",
    "초반형": "#54A24B",
}
CLASS_ORDER = ["종반형", "중반형", "복합형", "초반형"]

SECTION_COLORS = {
    "코너": "#4C78A8",
    "직선": "#F58518",
    "오르막": "#E45756",
    "내리막": "#72B7B2",
}
SECTION_ORDER = ["코너", "직선", "오르막", "내리막"]

SKILL_TIERS = ["필수", "추천", "있으면 좋음", "비추"]
SKILL_TIER_RANK = {tier: idx for idx, tier in enumerate(SKILL_TIERS)}
SKILL_TIER_BADGE = {
    "필수": "🔴 필수",
    "추천": "🔵 추천",
    "있으면 좋음": "🟢 있으면 좋음",
    "비추": "⚪ 비추",
}


def _is_character_builtin_rare(name: object, grade: object) -> bool:
    """
    '귀신' 계열·'첫 봄바람'은 특정 캐릭터에 내장된 공용 레어 스킬이다.
    범용 추천에서는 상위 등급으로 올리지 않고 최대 '있으면 좋음'까지만 노출한다.
    """
    if str(grade) != "레어":
        return False
    normalized = str(name).replace(" ", "")
    return "귀신" in normalized or normalized == "첫봄바람"


# 히어로 오른쪽 배경 아트. False로 바꾸면 기존 블루 그라데이션 히어로로 즉시 롤백됩니다.
HERO_ART_ENABLED = True
HERO_ART_FILES = ("m_introduction_4th_hero.webp", "m_introduction_4th.png")


@st.cache_data(show_spinner=False)
def _load_hero_art_uri(filename: str) -> str:
    """히어로 배경 이미지를 data URI로 1회만 인코딩해 재사용한다."""
    import base64

    path = DATA_DIR / filename
    if not path.exists():
        return ""
    mime = "image/webp" if path.suffix.lower() == ".webp" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def _keep(key: str, default):
    """비활성 탭에서 위젯이 언마운트돼도 직전 선택값을 복원한다."""
    return st.session_state.get(f"_keep_{key}", default)


def _remember(key: str, value) -> None:
    st.session_state[f"_keep_{key}"] = value

CARD_TYPE_ORDER = ["스피드", "스태미나", "파워", "근성", "지능", "친구/그룹"]
CARD_TYPE_COLOR = {
    "스피드": "#2563EB",
    "스태미나": "#DC2626",
    "파워": "#EA580C",
    "근성": "#DB2777",
    "지능": "#16A34A",
    "친구/그룹": "#D97706",
}

VENUE_ORDER = [
    "도쿄", "나카야마", "삿포로", "한신", "교토", "주쿄", "니가타",
    "후쿠시마", "하코다테", "고쿠라", "가와사키", "모리오카", "오이",
    "후나바시", "롱샹", "추가 해외 코스(원천 라벨 미확인)",
]

# 코스ID 앞 3자리(prefix) → GameTora (track_id, url_slug, 표시 경기장명) 매핑
GAMETORA_TRACK_MAP: dict[int, tuple[str, str, str]] = {
    101: ("10001", "sapporo", "삿포로"),
    102: ("10002", "hakodate", "하코다테"),
    103: ("10003", "niigata", "니가타"),
    104: ("10004", "fukushima", "후쿠시마"),
    105: ("10005", "nakayama", "나카야마"),
    106: ("10006", "tokyo", "도쿄"),
    107: ("10007", "chukyo", "츄쿄(주쿄)"),
    108: ("10008", "kyoto", "교토"),
    109: ("10009", "hanshin", "한신"),
    110: ("10010", "kokura", "코쿠라(고쿠라)"),
    111: ("10101", "ooi", "오이"),
    112: ("10201", "longchamp", "롱샹"),
    113: ("10103", "kawasaki", "가와사키"),
    114: ("10104", "funabashi", "후나바시"),
    115: ("10105", "morioka", "모리오카"),
    116: ("10202", "santa_anita", "산타 아니타 파크"),
    117: ("10203", "del_mar", "델마"),
}
# 구버전 코스ID(11605) → GameTora 현행 산타 아니타 2000m 잔디 이미지 ID 보정
GAMETORA_COURSE_ID_ALIAS: dict[int, int] = {
    11605: 11612,
}


def get_gametora_racetrack_assets(course_id: int) -> dict[str, str]:
    """
    선택된 코스ID에 대응하는 GameTora 경기장 전경 아이콘 및
    한국어 세부 코스 다이어그램(간략형/범례포함 전체형) URL을 반환한다.
    """
    prefix = int(course_id) // 100
    track_id, slug, track_ko = GAMETORA_TRACK_MAP.get(
        prefix, ("10006", "tokyo", "도쿄")
    )
    img_course_id = GAMETORA_COURSE_ID_ALIAS.get(int(course_id), int(course_id))
    return {
        "track_id": track_id,
        "slug": slug,
        "track_ko": track_ko,
        "img_course_id": str(img_course_id),
        "icon_url": f"https://media.gametora.com/umamusume/racetrack/icon/{track_id}.png",
        "simple_url": f"https://media.gametora.com/umamusume/racetrack/simple/ko/{track_id}/{img_course_id}.png",
        "full_url": f"https://media.gametora.com/umamusume/racetrack/full/ko/{track_id}/{img_course_id}.png",
        "page_url": f"https://gametora.com/ko/umamusume/racetracks/{slug}",
    }


# -----------------------------------------------------------------------------
# 1. 공통 유틸리티
# -----------------------------------------------------------------------------
def _resolve_csv_path(filename: str) -> Path | None:
    """공백 파일명과 밑줄 파일명을 모두 자동 매칭한다."""
    candidates = [
        DATA_DIR / filename,
        DATA_DIR / filename.replace(" ", "_"),
    ]
    for path in candidates:
        if path.exists():
            return path
    suffix = filename.split("-")[-1].strip()
    matches = sorted(DATA_DIR.glob(f"*{suffix}"))
    return matches[0] if matches else None


def _read_csv_robust(path: Path, **kwargs) -> pd.DataFrame:
    """UTF-8(BOM) → CP949 → UTF-8 순으로 인코딩을 방어적으로 시도한다."""
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp949", "utf-8"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"CSV 인코딩을 해석할 수 없습니다: {path.name}") from last_error


def _pct_to_float(series: pd.Series) -> pd.Series:
    """퍼센트 표기('89.8%', '50 %', '1,234%', 'N/A' 등)를 안전하게 float로 변환한다."""
    s = series.astype("string").str.strip()
    s = s.str.replace("％", "%", regex=False)
    s = s.str.rstrip("%")
    s = s.str.replace(",", "", regex=False)
    s = s.str.replace("—", "", regex=False)
    s = s.str.replace("–", "", regex=False)
    s = s.str.extract(r"(-?\d+(?:\.\d+)?)")[0]
    return pd.to_numeric(s, errors="coerce").fillna(0.0).astype(float)


def _norm_skill(name: object) -> str:
    """'코너 달인○' ↔ '[중거리] 코너 달인'처럼 표기 차이를 흡수해 정규화한다."""
    s = str(name) if name is not None else ""
    s = re.sub(r"^\[[^\]]+\]\s*", "", s.strip())
    s = s.replace("○", "").replace("◎", "").replace("×", "")
    return re.sub(r"\s+", "", s)


def _parse_bracket_tokens(raw_tags: set[str] | list[str]) -> tuple[set[str], set[str], set[str]]:
    """'[]' 안의 문자열에서 각질 / 거리 / 마장(노면) 태그를 분리 추출한다."""
    styles: set[str] = set()
    dists: set[str] = set()
    surfaces: set[str] = set()
    for tag in raw_tags:
        for tok in re.split(r"[/,·\s()]+", str(tag)):
            tok = tok.strip()
            if tok in STYLES:
                styles.add(tok)
            elif tok in DIST_CLASSES:
                dists.add(tok)
            elif tok in SURFACES:
                surfaces.add(tok)
    return styles, dists, surfaces


def _require_columns(df: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} 파일에 필요한 컬럼이 없습니다: {missing}")


def _escape_html(text: object) -> str:
    s = str(text) if text is not None else ""
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _infer_phase_from_section_text(section_text: str, factor_text: str) -> tuple[float, float, float]:
    """07_거리별발동에 없는 10_카드시트 스킬의 초/중/종반 비중을 01_총스킬DB 발동 구간에서 추정한다."""
    text = f"{section_text} {factor_text}"
    if "초반" in text or "스타트" in text or "게이트" in text:
        return (90.0, 10.0, 0.0)
    if "종반" in text or "라스트 스퍼트" in text or "최종 직선" in text or "최종 코너" in text:
        return (0.0, 10.0, 90.0)
    if "중반 후반" in text:
        return (0.0, 80.0, 20.0)
    if "중반" in text:
        return (0.0, 100.0, 0.0)
    if "코스·잔여거리" in text:
        return (10.0, 35.0, 55.0)
    if "패시브" in text:
        return (34.0, 33.0, 33.0)
    return (10.0, 55.0, 35.0)


# -----------------------------------------------------------------------------
# 2. CSV 로딩 (st.cache_data)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_combos(path_str: str) -> pd.DataFrame:
    df = _read_csv_robust(Path(path_str))
    df.columns = [str(c).strip() for c in df.columns]
    _require_columns(
        df,
        ["캐릭터", "승부복", "조합 번호", "Lv3 선택", "Lv5 선택", "조합 분류",
         "초반 근거", "중반 근거", "종반 근거", "판정 계수"],
        "03_선택조합",
    )

    for col in ["초반 근거", "중반 근거", "종반 근거", "판정 계수"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
    df["조합 번호"] = pd.to_numeric(df["조합 번호"], errors="coerce").fillna(0).astype(int)

    text_cols = ["연구키", "캐릭터", "승부복", "고유기", "Lv3 선택", "Lv5 선택", "조합 분류", "주의사항"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        else:
            df[col] = ""
    return df


@st.cache_data(show_spinner=False)
def load_courses(path_str: str) -> pd.DataFrame:
    df = _read_csv_robust(Path(path_str))
    df.columns = [str(c).strip() for c in df.columns]
    _require_columns(
        df,
        ["코스ID", "거리구분", "경기장", "노면", "거리(m)", "종반 시작(m)", "코너 수", "직선 수"],
        "04_코스DB",
    )

    for col in ["코스ID", "거리(m)", "초반 종료(m)", "종반 시작(m)", "코너 수", "직선 수"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["코스ID", "경기장", "노면", "거리(m)"]).copy()
    df["코스ID"] = df["코스ID"].astype(int)
    df["거리(m)"] = df["거리(m)"].astype(int)
    df["코너 수"] = df["코너 수"].fillna(0).astype(int)
    df["직선 수"] = df["직선 수"].fillna(0).astype(int)

    for col in ["거리구분", "경기장", "노면"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    for col in ["코너 초반", "코너 중반", "코너 종반", "직선 초반", "직선 중반", "직선 종반"]:
        if col in df.columns:
            df[f"{col}_pct"] = _pct_to_float(df[col])
    return df


@st.cache_data(show_spinner=False)
def load_sections(path_str: str) -> pd.DataFrame:
    df = _read_csv_robust(Path(path_str))
    df.columns = [str(c).strip() for c in df.columns]
    _require_columns(
        df,
        ["코스ID", "거리구분", "경기장", "노면", "거리(m)", "구간 종류", "구간 번호",
         "시작(m)", "끝(m)", "길이(m)"],
        "05_코스구간",
    )

    for col in ["코스ID", "거리(m)", "구간 번호", "시작(m)", "끝(m)", "길이(m)",
                "초반(m)", "중반(m)", "종반(m)"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["코스ID", "구간 종류", "시작(m)", "끝(m)"]).copy()
    df["코스ID"] = df["코스ID"].astype(int)
    df["구간 번호"] = df["구간 번호"].fillna(0).astype(int)
    df["구간 종류"] = df["구간 종류"].fillna("").astype(str).str.strip()

    for col in ["거리(m)", "시작(m)", "끝(m)", "길이(m)", "초반(m)", "중반(m)", "종반(m)"]:
        if col in df.columns:
            df[col] = df[col].fillna(0.0).astype(float)

    zero_len = df["길이(m)"] <= 0
    df.loc[zero_len, "길이(m)"] = (df.loc[zero_len, "끝(m)"] - df.loc[zero_len, "시작(m)"]).clip(lower=0)
    return df


@st.cache_data(show_spinner=False)
def load_skill_db(path_str: str) -> pd.DataFrame:
    df = _read_csv_robust(Path(path_str))
    df.columns = [str(c).strip() for c in df.columns]
    _require_columns(df, ["스킬ID", "스킬명", "등급", "효과 계열"], "01_총스킬DB")

    df["스킬ID"] = pd.to_numeric(df["스킬ID"], errors="coerce")
    df = df.dropna(subset=["스킬ID"]).copy()
    df["스킬ID"] = df["스킬ID"].astype(int)

    for col in ["스킬명", "등급", "효과 계열", "적용 거리·작전·환경", "발동 구간", "주요 발동 요인", "엔진 조건식"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        else:
            df[col] = ""

    for col in ["목표속도 +m/s", "현재속도 +m/s", "가속도 +m/s²", "기준 지속시간(s / 1000m)"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    df["_norm_name"] = df["스킬명"].apply(_norm_skill)
    return df


@st.cache_data(show_spinner=False)
def load_dist_skills(path_str: str, skill_path_str: str) -> pd.DataFrame:
    df = _read_csv_robust(Path(path_str), dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    _require_columns(
        df,
        ["구분", "스킬ID / 연구키", "스킬명", "거리구분", "초반 비중", "중반 비중",
         "종반 비중", "기대 역할", "조건식"],
        "07_거리별발동",
    )

    for col in ["초반 비중", "중반 비중", "종반 비중"]:
        df[col] = _pct_to_float(df[col])
    if "분석 코스 수" in df.columns:
        df["분석 코스 수"] = pd.to_numeric(df["분석 코스 수"], errors="coerce").fillna(0).astype(int)
    else:
        df["분석 코스 수"] = 0

    for col in ["구분", "스킬ID / 연구키", "캐릭터", "스킬명", "스킬 종류·분기",
                "거리구분", "발동 위치 타입", "기대 역할", "조건식", "주의·검증"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        else:
            df[col] = ""

    df["스킬ID_num"] = pd.to_numeric(df["스킬ID / 연구키"], errors="coerce")
    df["is_unique_evo"] = (df["구분"] == "고유·진화") | df["스킬ID / 연구키"].str.startswith("K")

    skill_db = load_skill_db(skill_path_str)
    if not skill_db.empty:
        merge_cols = [
            "스킬ID", "등급", "효과 계열", "적용 거리·작전·환경",
            "가속도 +m/s²", "목표속도 +m/s", "현재속도 +m/s",
        ]
        merge_cols = [c for c in merge_cols if c in skill_db.columns]
        df = df.merge(
            skill_db[merge_cols],
            left_on="스킬ID_num",
            right_on="스킬ID",
            how="left",
        )

    for col in ["등급", "효과 계열", "적용 거리·작전·환경"]:
        if col not in df.columns:
            df[col] = ""
    for col in ["가속도 +m/s²", "목표속도 +m/s", "현재속도 +m/s"]:
        if col not in df.columns:
            df[col] = np.nan

    df["등급"] = df["등급"].replace({"": np.nan}).fillna("고유/진화")
    df["효과 계열"] = df["효과 계열"].replace({"": np.nan}).fillna("캐릭터 고유·진화")
    df["적용 거리·작전·환경"] = df["적용 거리·작전·환경"].fillna("")
    df["_norm"] = df["스킬명"].map(_norm_skill)
    return df


@st.cache_data(show_spinner=False)
def load_course_skill_phases(path_str: str) -> pd.DataFrame:
    """
    06_스킬별코스.csv: 코스ID별 위치 의존 스킬의 초/중/종반 비중.
    07_거리별발동(거리구분 평균)보다 정밀한 값을 제공하는 선택적 보강 데이터.
    """
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame(
            columns=["코스ID", "_norm", "초반 비중", "중반 비중", "종반 비중"]
        )

    df = _read_csv_robust(path, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    _require_columns(
        df,
        ["코스ID", "스킬명", "초반 비중", "중반 비중", "종반 비중"],
        "06_스킬별코스",
    )
    df["코스ID"] = pd.to_numeric(df["코스ID"], errors="coerce").astype("Int64")
    for col in ["초반 비중", "중반 비중", "종반 비중"]:
        df[col] = _pct_to_float(df[col])
    df["_norm"] = df["스킬명"].map(_norm_skill)
    keep = ["코스ID", "_norm", "스킬명", "초반 비중", "중반 비중", "종반 비중"]
    if "난수 종류" in df.columns:
        df["난수 종류"] = df["난수 종류"].fillna("").astype(str).str.strip()
        keep.append("난수 종류")
    return (
        df[keep]
        .dropna(subset=["코스ID", "_norm"])
        .drop_duplicates(["코스ID", "_norm"], keep="first")
        .reset_index(drop=True)
    )


def apply_course_skill_phases(
    dist: pd.DataFrame,
    course_phases: pd.DataFrame,
    course_id: int,
) -> pd.DataFrame:
    """선택 코스의 06 구간 비중으로 07의 거리 평균값을 덮어쓴다. (없는 스킬은 07 유지)"""
    if dist.empty or course_phases.empty:
        return dist

    sub = course_phases[course_phases["코스ID"] == course_id]
    if sub.empty:
        return dist

    sub = sub.set_index("_norm")
    out = dist.copy()
    if "_norm" not in out.columns:
        out["_norm"] = out["스킬명"].map(_norm_skill)

    for col in ["초반 비중", "중반 비중", "종반 비중"]:
        mapped = out["_norm"].map(sub[col])
        mask = mapped.notna()
        if mask.any():
            out.loc[mask, col] = mapped[mask].astype(float)
    return out


@st.cache_data(show_spinner=False)
def load_char_skills(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame(columns=["캐릭터", "스킬명"])

    df = _read_csv_robust(path, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    if not {"캐릭터", "스킬명"}.issubset(df.columns):
        return pd.DataFrame(columns=["캐릭터", "스킬명"])

    for col in ["캐릭터", "스킬명"]:
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df[["캐릭터", "스킬명"]]


@st.cache_data(show_spinner=False)
def load_support_cards(path_str: str) -> tuple[dict[str, dict[str, object]], list[dict[str, object]], int]:
    """
    10_카드시트.csv (헤더 없음) 파싱:
    - A열(0): 카드명 / B열(1): 타입(서포트카드 6종만 포함, '우마무스메' 제외)
    - C열(2): 카드 이미지 URL / D열(3)~AD열(34): 획득 가능 스킬 및 [각질/마장] 태그
    반환: (스킬별 카드 매핑 dict, 전체 서포트카드 카탈로그 list, 서포트카드 총 장수)
    """
    path = Path(path_str)
    if not path.exists():
        return {}, [], 0

    df = _read_csv_robust(path, header=None, dtype=str)
    if df.shape[1] < 4:
        return {}, [], 0

    type_rank = {t: i for i, t in enumerate(CARD_TYPE_ORDER)}
    skill_col_end = min(35, df.shape[1])

    card_db: dict[str, dict[str, object]] = {}
    card_catalog: list[dict[str, object]] = []
    seen_card_names: set[str] = set()

    for _, row in df.iterrows():
        card_name = str(row[0]).strip() if pd.notna(row[0]) else ""
        card_type = str(row[1]).strip() if pd.notna(row[1]) else ""
        card_img = str(row[2]).strip() if pd.notna(row[2]) else ""
        if not card_name or card_type == "우마무스메" or not card_img.startswith("http"):
            continue

        card_char = re.sub(r"^\[[^\]]+\]\s*", "", card_name).strip()
        card_skills: dict[str, str] = {}

        for col in range(3, skill_col_end):
            val = row[col]
            if pd.isna(val):
                continue
            raw = str(val).strip()
            if not raw or raw == "#REF!":
                continue

            m = re.match(r"^\[([^\]]+)\]\s*(.+)$", raw)
            bracket = m.group(1).strip() if m else ""
            clean_name = m.group(2).strip() if m else raw
            norm_key = _norm_skill(clean_name)
            if not norm_key:
                continue

            card_skills[norm_key] = clean_name
            entry = card_db.setdefault(
                norm_key,
                {
                    "display_name": clean_name,
                    "raw_tags": set(),
                    "cards_by_name": {},
                },
            )
            if bracket:
                entry["raw_tags"].add(bracket)
            if card_name not in entry["cards_by_name"]:
                entry["cards_by_name"][card_name] = {
                    "카드명": card_name,
                    "캐릭터": card_char,
                    "타입": card_type,
                    "이미지": card_img,
                    "원본": raw,
                }

        if card_name not in seen_card_names:
            seen_card_names.add(card_name)
            card_catalog.append({
                "카드명": card_name,
                "캐릭터": card_char,
                "타입": card_type,
                "이미지": card_img,
                "skills": sorted(card_skills.keys()),
                # 매 rerun마다 set()을 다시 만들지 않도록 미리 계산해 둔다.
                "skills_set": set(card_skills.keys()),
                "skill_names": card_skills,
            })

    result: dict[str, dict[str, object]] = {}
    for norm_key, entry in card_db.items():
        styles, dists, surfaces = _parse_bracket_tokens(entry["raw_tags"])
        cards = sorted(
            entry["cards_by_name"].values(),
            key=lambda c: (type_rank.get(c["타입"], 99), c["카드명"]),
        )
        result[norm_key] = {
            "display_name": entry["display_name"],
            "styles": sorted(styles),
            "dists": sorted(dists),
            "surfaces": sorted(surfaces),
            "cards": cards,
        }

    card_catalog.sort(key=lambda c: (type_rank.get(str(c["타입"]), 99), str(c["카드명"])))
    return result, card_catalog, len(card_catalog)


# -----------------------------------------------------------------------------
# 3. 작전(각질) 태깅
# -----------------------------------------------------------------------------
def build_style_map(combos: pd.DataFrame, char_skills: pd.DataFrame) -> pd.DataFrame:
    profiles = combos.groupby("캐릭터")[["초반 근거", "중반 근거", "종반 근거"]].mean()
    if profiles.empty:
        return pd.DataFrame(columns=["캐릭터", "작전 태그", "_tags", "태깅 근거"])

    explicit: dict[str, list[str]] = {}
    if not char_skills.empty and {"캐릭터", "스킬명"}.issubset(char_skills.columns):
        for character, group in char_skills.groupby("캐릭터"):
            names = group["스킬명"].astype(str)
            tags = [style for style in STYLES if names.str.contains(style, regex=False).any()]
            if tags:
                explicit[str(character)] = tags

    rows: list[dict[str, object]] = []
    for character, profile in profiles.iterrows():
        if character in explicit:
            tags = explicit[character]
            basis = "캐릭터 스킬명 태그"
        else:
            total = float(profile.sum())
            if total <= 0:
                tags, basis = ["선행"], "기본값"
            else:
                early = float(profile["초반 근거"]) / total
                mid = float(profile["중반 근거"]) / total
                final = float(profile["종반 근거"]) / total
                if early >= max(mid, final):
                    tags, basis = ["도주"], "위상 프로파일(초반 우세)"
                elif mid >= final:
                    tags, basis = ["선행"], "위상 프로파일(중반 우세)"
                elif mid >= 0.35:
                    tags, basis = ["선입"], "위상 프로파일(중반·종반 균형)"
                else:
                    tags, basis = ["추입"], "위상 프로파일(종반 우세)"

        rows.append({
            "캐릭터": character,
            "작전 태그": "·".join(tags),
            "_tags": tags,
            "태깅 근거": basis,
        })

    return pd.DataFrame(rows)


def attach_style_tags(combos: pd.DataFrame, char_skills: pd.DataFrame) -> pd.DataFrame:
    style_df = build_style_map(combos, char_skills)
    df = combos.merge(style_df, on="캐릭터", how="left")
    df["작전 태그"] = df["작전 태그"].fillna("선행")
    df["_tags"] = df["_tags"].apply(lambda value: value if isinstance(value, list) else ["선행"])
    df["태깅 근거"] = df["태깅 근거"].fillna("기본값")
    return df


# -----------------------------------------------------------------------------
# 4. 코스·모드 기반 은닉형 자동 가중치 엔진
# -----------------------------------------------------------------------------
def compute_course_profile(
    course: pd.Series,
    sections_all: pd.DataFrame,
    mode: str,
    season: str = "봄",
    weather: str = "맑음",
    ground: str = "양호",
) -> dict[str, object]:
    course_id = int(course["코스ID"])
    venue = str(course["경기장"])
    distance = int(course["거리(m)"])
    final_start = distance * 2.0 / 3.0
    dist_class = str(course["거리구분"])
    surface = str(course["노면"])
    corner_cnt = int(course.get("코너 수", 0))
    direction = get_course_direction(course_id, venue)
    is_basis_distance = (distance % 400 == 0)
    basis_label = "근간거리" if is_basis_distance else "비근간거리"
    gt_assets = get_gametora_racetrack_assets(course_id)
    track_id = gt_assets["track_id"]

    c_sec = sections_all[sections_all["코스ID"] == course_id]
    corners = c_sec[c_sec["구간 종류"] == "코너"]
    straights = c_sec[c_sec["구간 종류"] == "직선"]
    uphills = c_sec[c_sec["구간 종류"] == "오르막"]
    downhills = c_sec[c_sec["구간 종류"] == "내리막"]

    has_corner = (corner_cnt > 0) and (not corners.empty)
    has_uphill = not uphills.empty
    has_downhill = not downhills.empty

    final_corner_overlap = False
    if has_corner:
        last_corner = corners.sort_values("끝(m)").iloc[-1]
        if float(last_corner["시작(m)"]) - 120.0 <= final_start <= float(last_corner["끝(m)"]) + 40.0:
            final_corner_overlap = True

    final_straight_len = 0.0
    if not straights.empty:
        final_straight_len = float(straights.sort_values("끝(m)").iloc[-1]["길이(m)"])

    uphill_in_final = bool(has_uphill and (uphills["종반(m)"] > 0).any())
    downhill_in_mid = bool(has_downhill and (downhills["중반(m)"] > 0).any())

    if mode == MODE_CM:
        w_early, w_mid, w_final = 0.18, 1.00, 1.32
    else:
        w_early, w_mid, w_final = 0.30, 1.32, 1.00

    dist_adj = {
        "단거리": (0.16, -0.06, 0.14),
        "마일": (0.08, 0.02, 0.08),
        "중거리": (0.00, 0.06, 0.04),
        "장거리": (-0.04, 0.18, -0.04),
    }
    de, dm, df_adj = dist_adj.get(dist_class, (0.0, 0.0, 0.0))
    w_early += de
    w_mid += dm
    w_final += df_adj

    corner_mid_pct = float(course.get("코너 중반_pct", 50.0) or 50.0)
    straight_final_pct = float(course.get("직선 종반_pct", 40.0) or 40.0)

    if has_corner:
        w_mid += ((corner_mid_pct - 50.0) / 100.0) * 0.24
        if corner_cnt >= 5:
            w_mid += 0.08
    else:
        w_early += 0.14
        w_final += 0.10

    if final_straight_len >= 450.0 or straight_final_pct >= 55.0:
        w_final += 0.12
    elif 0 < final_straight_len <= 320.0:
        w_mid += 0.12

    if final_corner_overlap:
        w_final += 0.08
    if uphill_in_final:
        w_final += 0.06
    if downhill_in_mid:
        w_mid += 0.05

    w_early = float(np.clip(w_early, 0.08, 0.65))
    w_mid = float(np.clip(w_mid, 0.65, 1.85))
    w_final = float(np.clip(w_final, 0.65, 1.85))

    traits: list[str] = [f"{direction} 방향" if direction != "직선" else "직선 코스", basis_label]
    if surface == "더트":
        traits.append("더트 마장")
    if final_straight_len >= 450.0:
        traits.append("긴 최종직선")
    elif 0 < final_straight_len <= 320.0:
        traits.append("짧은 최종직선")
    if final_corner_overlap:
        traits.append("최종코너 종반연결")
    if not has_uphill and not has_downhill:
        traits.append("평탄 지형")
    else:
        if has_uphill:
            traits.append("오르막 포함")
        if has_downhill:
            traits.append("내리막 포함")

    return {
        "w_early": w_early,
        "w_mid": w_mid,
        "w_final": w_final,
        "course_id": course_id,
        "track_id": track_id,
        "venue": venue,
        "distance": distance,
        "dist_class": dist_class,
        "surface": surface,
        "direction": direction,
        "is_basis_distance": is_basis_distance,
        "basis_label": basis_label,
        "season": season,
        "weather": weather,
        "ground": ground,
        "has_corner": has_corner,
        "has_uphill": has_uphill,
        "has_downhill": has_downhill,
        "final_corner_overlap": final_corner_overlap,
        "final_straight_len": final_straight_len,
        "uphill_in_final": uphill_in_final,
        "downhill_in_mid": downhill_in_mid,
        "corner_cnt": corner_cnt,
        "corner_mid_pct": corner_mid_pct,
        "traits": traits,
    }


# -----------------------------------------------------------------------------
# 5. 캐릭터 조합 점수 및 추천 등급 산정
# -----------------------------------------------------------------------------
def score_combos(df: pd.DataFrame, profile: dict[str, object]) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy()
    if out.empty:
        out["최종 점수"] = pd.Series(dtype=float)
        out["티어"] = pd.Series(dtype=str)
        out["점수 백분위"] = pd.Series(dtype=float)
        return out, {"q90": 0.0, "q75": 0.0, "q50": 0.0}

    w_early = float(profile["w_early"])
    w_mid = float(profile["w_mid"])
    w_final = float(profile["w_final"])

    out["최종 점수"] = (
        out["초반 근거"] * (w_early * 0.35)
        + out["중반 근거"] * w_mid
        + out["종반 근거"] * w_final
    )

    q90 = float(out["최종 점수"].quantile(0.90))
    q75 = float(out["최종 점수"].quantile(0.75))
    q50 = float(out["최종 점수"].quantile(0.50))

    scores = out["최종 점수"].to_numpy()
    tiers = np.full(len(out), "C", dtype=object)
    tiers[scores >= q50] = "B"
    tiers[scores >= q75] = "A"
    tiers[scores >= q90] = "S"

    out["티어"] = tiers
    out["점수 백분위"] = out["최종 점수"].rank(pct=True, method="average")
    out = out.sort_values(["최종 점수", "판정 계수"], ascending=False).reset_index(drop=True)
    return out, {"q90": q90, "q75": q75, "q50": q50}


# -----------------------------------------------------------------------------
# 6. 공용 스킬 풀 (레어 / 일반 분리) & 각질·마장 가중치 추천 엔진
# -----------------------------------------------------------------------------
def _is_env_target_skill_row(srow: pd.Series) -> bool:
    """01_총스킬DB에서 경기장·방향·계절·날씨·근간/비근간·마장환경 특화 스킬(×/◎/서투름/일본어 제외)인지 판별한다."""
    name = str(srow.get("스킬명", "")).strip()
    if not name or name.endswith("◎") or name.endswith("×") or "서투름" in name or "성격" in name:
        return False
    # 일본어 가나 포함 미번역 행 제외
    if re.search(r"[\u3040-\u30ff]", name):
        return False
    cond = f"{srow.get('엔진 조건식', '')} {srow.get('적용 거리·작전·환경', '')} {name}"
    env_kw = (
        "track_id", "rotation", "weather", "season", "is_basis_distance",
        "ground_condition", "is_dirtgrade", "경기장", "방향", "근간거리",
        "양호한", "진창길", "우마무스메", "맑은 날", "흐린 날", "비 오는 날",
        "눈 오는 날", "봄바람", "초가을", "흙투성이", "흙장난", "교류 대상경주",
    )
    return any(k in cond for k in env_kw)


def build_common_skill_pools(
    dist: pd.DataFrame,
    skill_db: pd.DataFrame,
    card_db: dict[str, dict[str, object]],
    course: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    선택된 코스(거리구분 · 노면)에 맞는 공용 스킬을 '레어'와 '일반' 두 개의 독립 DataFrame으로 분리 반환한다.
    07_거리별발동 + 10_카드시트 활성 스킬 + 01_총스킬DB 환경(경기장/방향/계절/날씨/거리/마장상태) 스킬을 통합한다.
    """
    dist_class = str(course["거리구분"])
    surface = str(course["노면"])

    base07 = dist[(~dist["is_unique_evo"]) & (dist["거리구분"] == dist_class)].copy()
    rare_rows: list[dict[str, object]] = []
    normal_rows: list[dict[str, object]] = []
    seen_rare_norms: set[str] = set()
    seen_normal_norms: set[str] = set()

    if not base07.empty:
        agg07 = (
            base07.groupby("스킬명", as_index=False)
            .agg(
                초반=("초반 비중", "mean"),
                중반=("중반 비중", "mean"),
                종반=("종반 비중", "mean"),
                역할=("기대 역할", "first"),
                효과=("효과 계열", "first"),
                등급=("등급", "first"),
                적용범위=("적용 거리·작전·환경", "first"),
                위치=("발동 위치 타입", "first"),
                조건=("조건식", "first"),
                코스수=("분석 코스 수", "max"),
                가속도=("가속도 +m/s²", "max"),
                목표속도=("목표속도 +m/s", "max"),
                현재속도=("현재속도 +m/s", "max"),
            )
        )
        for _, r in agg07.iterrows():
            name = str(r["스킬명"])
            grade = str(r["등급"])
            nk = _norm_skill(name)

            cinfo = card_db.get(nk)
            cards = list(cinfo["cards"]) if cinfo else []
            styles = set(cinfo["styles"]) if cinfo else set()
            dists = set(cinfo["dists"]) if cinfo else set()
            surfs = set(cinfo["surfaces"]) if cinfo else set()

            s01, d01, sf01 = _parse_bracket_tokens([str(r["적용범위"])])
            if not styles:
                styles |= s01
            if not dists:
                dists |= d01
            if not surfs:
                surfs |= sf01

            if surfs and surface not in surfs:
                continue

            item = {
                "스킬명": name,
                "_norm": nk,
                "초반": float(r["초반"]),
                "중반": float(r["중반"]),
                "종반": float(r["종반"]),
                "역할": str(r["역할"]),
                "효과": str(r["효과"]),
                "등급": grade,
                "적용범위": str(r["적용범위"]),
                "위치": str(r["위치"]),
                "종류": f"공용·{grade}",
                "조건": str(r["조건"]),
                "코스수": int(r["코스수"]),
                "가속도": r["가속도"],
                "목표속도": r["목표속도"],
                "현재속도": r["현재속도"],
                "styles": sorted(styles),
                "dists": sorted(dists),
                "surfaces": sorted(surfs),
                "cards": cards,
                "카드수": len(cards),
                "출처": "07_거리별발동",
            }
            if grade == "레어":
                seen_rare_norms.add(nk)
                rare_rows.append(item)
            else:
                seen_normal_norms.add(nk)
                normal_rows.append(item)

    # 10_카드시트 × 01_총스킬DB 일반 스킬 편입 (패시브 환경 스킬 포함, 디버프/×/◎ 제외)
    if not skill_db.empty:
        clean01 = skill_db[
            ~skill_db["스킬명"].str.endswith("◎", na=False)
            & ~skill_db["스킬명"].str.endswith("×", na=False)
        ]
        normal01 = (
            clean01[clean01["등급"] == "일반"]
            .drop_duplicates("_norm_name")
            .set_index("_norm_name")
        )
        for nk, cinfo in card_db.items():
            if nk in seen_normal_norms or nk not in normal01.index:
                continue
            srow = normal01.loc[nk]
            eff = str(srow["효과 계열"])
            if eff == "디버프 계열":
                continue
            if eff == "패시브·능력치" and not _is_env_target_skill_row(srow):
                continue

            styles = set(cinfo["styles"])
            dists = set(cinfo["dists"])
            surfs = set(cinfo["surfaces"])
            s01, d01, sf01 = _parse_bracket_tokens([str(srow["적용 거리·작전·환경"])])
            if not styles:
                styles |= s01
            if not dists:
                dists |= d01
            if not surfs:
                surfs |= sf01

            if dists and dist_class not in dists:
                continue
            if surfs and surface not in surfs:
                continue

            early_p, mid_p, final_p = _infer_phase_from_section_text(
                str(srow["발동 구간"]), str(srow["주요 발동 요인"])
            )
            seen_normal_norms.add(nk)
            cards = list(cinfo["cards"])
            normal_rows.append({
                "스킬명": str(srow["스킬명"]) or str(cinfo["display_name"]),
                "_norm": nk,
                "초반": early_p,
                "중반": mid_p,
                "종반": final_p,
                "역할": str(srow["발동 구간"]) or eff,
                "효과": eff,
                "등급": "일반",
                "적용범위": str(srow["적용 거리·작전·환경"]),
                "위치": str(srow["주요 발동 요인"]) or str(srow["발동 구간"]),
                "종류": "공용·일반",
                "조건": str(srow["엔진 조건식"]),
                "코스수": 0,
                "가속도": srow["가속도 +m/s²"],
                "목표속도": srow["목표속도 +m/s"],
                "현재속도": srow["현재속도 +m/s"],
                "styles": sorted(styles),
                "dists": sorted(dists),
                "surfaces": sorted(surfs),
                "cards": cards,
                "카드수": len(cards),
                "출처": "10_카드시트",
            })

        # 01_총스킬DB의 환경 특화 스킬(레어 귀신류 및 카드 미등록 경기장 패시브○) 보강 편입
        for _, srow in clean01.iterrows():
            if not _is_env_target_skill_row(srow):
                continue
            grade = str(srow["등급"])
            nk = str(srow["_norm_name"])
            if grade == "레어" and nk in seen_rare_norms:
                continue
            if grade == "일반" and nk in seen_normal_norms:
                continue

            cinfo = card_db.get(nk)
            cards = list(cinfo["cards"]) if cinfo else []
            styles, dists, surfs = _parse_bracket_tokens([str(srow["적용 거리·작전·환경"])])
            if cinfo:
                styles |= set(cinfo["styles"])
                dists |= set(cinfo["dists"])
                surfs |= set(cinfo["surfaces"])

            if dists and dist_class not in dists:
                continue
            if surfs and surface not in surfs:
                continue

            early_p, mid_p, final_p = _infer_phase_from_section_text(
                str(srow["발동 구간"]), str(srow["주요 발동 요인"])
            )
            item = {
                "스킬명": str(srow["스킬명"]),
                "_norm": nk,
                "초반": early_p,
                "중반": mid_p,
                "종반": final_p,
                "역할": str(srow["발동 구간"]) or str(srow["효과 계열"]),
                "효과": str(srow["효과 계열"]),
                "등급": grade,
                "적용범위": str(srow["적용 거리·작전·환경"]),
                "위치": str(srow["주요 발동 요인"]) or str(srow["발동 구간"]),
                "종류": f"공용·{grade}",
                "조건": str(srow["엔진 조건식"]),
                "코스수": 0,
                "가속도": srow["가속도 +m/s²"],
                "목표속도": srow["목표속도 +m/s"],
                "현재속도": srow["현재속도 +m/s"],
                "styles": sorted(styles),
                "dists": sorted(dists),
                "surfaces": sorted(surfs),
                "cards": cards,
                "카드수": len(cards),
                "출처": "01_총스킬DB",
            }
            if grade == "레어":
                seen_rare_norms.add(nk)
                rare_rows.append(item)
            else:
                seen_normal_norms.add(nk)
                normal_rows.append(item)

    return pd.DataFrame(rare_rows), pd.DataFrame(normal_rows)


def _evaluate_env_match(
    name: str,
    cond: str,
    scope_text: str,
    dists: list[str],
    surfaces: list[str],
    profile: dict[str, object],
) -> tuple[bool, bool, list[str]]:
    """
    스킬이 경기장·방향·계절·날씨·거리(근간/비근간·거리구분)·환경(마장상태·노면) 조건을
    가지고 있는지 검사해 (완벽일치 여부, 불일치 탈락 여부, 일치 태그 리스트)를 반환한다.
    """
    venue = str(profile["venue"])
    track_id = str(profile["track_id"])
    direction = str(profile["direction"])
    season = str(profile["season"])
    weather = str(profile["weather"])
    ground = str(profile["ground"])
    surface = str(profile["surface"])
    dist_class = str(profile["dist_class"])
    is_basis = bool(profile["is_basis_distance"])

    text = f"{name} {cond} {scope_text}"
    matched_tags: list[str] = []
    mismatched_tags: list[str] = []

    # 1) 경기장 매칭 (도쿄/삿포로/교토/나카야마/한신/주쿄/니가타/후쿠시마/하코다테/고쿠라/오이/가와사키/후나바시/모리오카/롱샹/교류 대상경주)
    venue_Rules = [
        ("도쿄", ("도쿄 경기장", "track_id==10006")),
        ("나카야마", ("나카야마 경기장", "track_id==10005")),
        ("한신", ("한신 경기장", "track_id==10009")),
        ("교토", ("교토 경기장", "요도가 점지한", "track_id==10008")),
        ("주쿄", ("츄쿄 경기장", "주쿄 경기장", "track_id==10007")),
        ("삿포로", ("삿포로 경기장", "track_id==10001")),
        ("하코다테", ("하코다테 경기장", "track_id==10002")),
        ("후쿠시마", ("후쿠시마 경기장", "track_id==10004")),
        ("니가타", ("니이가타 경기장", "니가타 경기장", "track_id==10003")),
        ("고쿠라", ("코쿠라 경기장", "고쿠라 경기장", "track_id==10010")),
        ("오이", ("오이 경기장", "track_id==10101")),
        ("가와사키", ("가와사키 경기장", "track_id==10103")),
        ("후나바시", ("후나바시 경기장", "track_id==10104")),
        ("모리오카", ("모리오카 경기장", "track_id==10105")),
        ("롱샹", ("롱샹 경기장", "track_id==10201")),
    ]
    for target_v, kws in venue_Rules:
        if any(k in text for k in kws):
            if venue == target_v:
                matched_tags.append(f"{venue} 경기장")
            else:
                mismatched_tags.append(f"{target_v} 전용")

    if "교류 대상경주" in text or "is_dirtgrade==1" in text:
        if venue in LOCAL_DIRT_VENUES or surface == "더트":
            matched_tags.append("지방·더트 경기장")
        else:
            mismatched_tags.append("교류(더트) 전용")

    # 2) 회전 방향 매칭 (시계(우) vs 반시계(좌))
    is_ccw = ("반시계" in text) or ("rotation==2" in text)
    is_cw = (not is_ccw) and (("시계(우)" in text) or ("시계 방향" in text) or ("rotation==1" in text))
    if is_cw:
        if direction == "시계(우)":
            matched_tags.append("시계(우) 방향")
        else:
            mismatched_tags.append("시계(우) 전용")
    elif is_ccw:
        if direction == "반시계(좌)":
            matched_tags.append("반시계(좌) 방향")
        else:
            mismatched_tags.append("반시계(좌) 전용")

    # 3) 계절 매칭 (봄/여름/가을/겨울)
    season_rules = [
        ("봄", ("봄 우마무스메", "첫 봄바람", "season==1", "season==5")),
        ("여름", ("여름 우마무스메", "season==2")),
        ("가을", ("가을 우마무스메", "초가을 강풍", "season==3")),
        ("겨울", ("겨울 우마무스메", "season==4")),
    ]
    req_seasons = [s_name for s_name, kws in season_rules if any(k in text for k in kws)]
    if req_seasons:
        if season in req_seasons:
            matched_tags.append(f"계절:{season}")
        else:
            mismatched_tags.append(f"{'·'.join(req_seasons)} 계절 전용")

    # 4) 날씨 매칭 (맑음/흐림/비/눈)
    weather_rules = [
        ("맑음", ("맑은 날", "weather==1")),
        ("흐림", ("흐린 날", "weather==2")),
        ("비", ("비 오는 날", "weather==3")),
        ("눈", ("눈 오는 날", "weather==4")),
    ]
    req_weathers = [w_name for w_name, kws in weather_rules if any(k in text for k in kws)]
    if req_weathers:
        if weather in req_weathers:
            matched_tags.append(f"날씨:{weather}")
        else:
            mismatched_tags.append(f"{'·'.join(req_weathers)} 날씨 전용")

    # 5) 거리 매칭 (근간거리 vs 비근간거리 + 선택 거리구분)
    is_non_basis_skill = ("비근간거리" in text) or ("is_basis_distance==0" in text)
    is_basis_skill = (not is_non_basis_skill) and (("근간거리" in text) or ("is_basis_distance==1" in text))
    if is_basis_skill:
        if is_basis:
            matched_tags.append("근간거리")
        else:
            mismatched_tags.append("근간거리 전용")
    elif is_non_basis_skill:
        if not is_basis:
            matched_tags.append("비근간거리")
        else:
            mismatched_tags.append("비근간거리 전용")

    if dists:
        if dist_class in dists:
            # 스킬명에 거리구분이 명시된 경우(예: 장거리 코너○, 장거리 직선○) 직접 거리 일치로 인정
            if dist_class in name:
                matched_tags.append(f"{dist_class}")
        else:
            mismatched_tags.append(f"타 거리({'·'.join(dists)})")

    # 6) 환경(마장 상태: 양호 / 다습·포화·불량 + 노면: 잔디/더트) 매칭
    is_good_ground_skill = ("양호한 경기장" in name) or ("양호한 주로" in scope_text) or ("ground_condition==1" in cond and "ground_condition==2" not in cond)
    is_heavy_dirty_skill = ("흙투성이" in name) or ("흙장난" in name)
    is_wet_ground_skill = (not is_heavy_dirty_skill) and (("진창길" in name) or ("불량 주로" in scope_text) or ("ground_condition==2" in cond))

    if is_good_ground_skill:
        if ground == "양호":
            matched_tags.append("환경:양호")
        else:
            mismatched_tags.append("양호 마장 전용")
    elif is_heavy_dirty_skill:
        if surface == "더트" and ground in ("포화", "불량"):
            matched_tags.append(f"더트·{ground} 환경")
        else:
            mismatched_tags.append("더트 포화·불량 전용")
    elif is_wet_ground_skill:
        if ground in ("다습", "포화", "불량"):
            matched_tags.append(f"환경:{ground}")
        else:
            mismatched_tags.append("다습·포화·불량 전용")

    if surfaces:
        if surface in surfaces:
            matched_tags.append(f"{surface} 마장")
        else:
            mismatched_tags.append(f"타 마장({'·'.join(surfaces)})")

    if mismatched_tags:
        return False, True, mismatched_tags
    if matched_tags:
        return True, False, matched_tags
    return False, False, []


def _format_tag_label(
    styles: list[str],
    dists: list[str],
    surfaces: list[str],
    env_tags: list[str] | None = None,
) -> str:
    parts: list[str] = []
    for item in list(env_tags or []) + list(surfaces) + list(dists) + list(styles):
        if item and item not in parts:
            parts.append(item)
    return " · ".join(f"[{p}]" for p in parts[:3]) if parts else "범용"


def score_and_classify_skills(
    base_df: pd.DataFrame,
    is_unique_mode: bool,
    profile: dict[str, object],
    mode: str,
    selected_style: str,
) -> pd.DataFrame:
    """
    코스 지형·은닉 가중치·모드·작전(각질)·[각질/마장] 태그를 종합해
    '필수 → 추천 → 있으면 좋음 → 비추' 4단계로 독립 분류한다.
    스킬이 경기장·방향·계절·날씨·거리·환경 조건과 일치하면 위상 가중치를 무시하고 추천도를 최상위로 격상한다.
    """
    if base_df.empty:
        return pd.DataFrame()

    if is_unique_mode:
        agg = (
            base_df.groupby(["캐릭터", "스킬명"], as_index=False)
            .agg(
                초반=("초반 비중", "mean"),
                중반=("중반 비중", "mean"),
                종반=("종반 비중", "mean"),
                역할=("기대 역할", "first"),
                효과=("효과 계열", "first"),
                등급=("등급", "first"),
                위치=("발동 위치 타입", "first"),
                종류=("스킬 종류·분기", "first"),
                조건=("조건식", "first"),
                코스수=("분석 코스 수", "max"),
                가속도=("가속도 +m/s²", "max"),
                목표속도=("목표속도 +m/s", "max"),
                현재속도=("현재속도 +m/s", "max"),
            )
        )
        agg["적용범위"] = ""
        agg["styles"] = agg.apply(
            lambda r: [s for s in STYLES if s in f"{r['스킬명']} {r['조건']}"], axis=1
        )
        agg["dists"] = [[] for _ in range(len(agg))]
        agg["surfaces"] = [[] for _ in range(len(agg))]
        agg["cards"] = [[] for _ in range(len(agg))]
        agg["카드수"] = 0
        agg["_norm"] = agg["스킬명"].apply(_norm_skill)
    else:
        agg = base_df.copy().reset_index(drop=True)
        if "적용범위" not in agg.columns:
            agg["적용범위"] = ""

    w_e = float(profile["w_early"])
    w_m = float(profile["w_mid"])
    w_f = float(profile["w_final"])
    w_sum = w_e + w_m + w_f
    ne, nm, nf = w_e / w_sum, w_m / w_sum, w_f / w_sum

    dist_class = str(profile["dist_class"])
    surface = str(profile["surface"])
    has_corner = bool(profile["has_corner"])
    has_uphill = bool(profile["has_uphill"])
    has_downhill = bool(profile["has_downhill"])
    final_corner_overlap = bool(profile["final_corner_overlap"])
    final_straight_len = float(profile["final_straight_len"])
    corner_cnt = int(profile["corner_cnt"])

    scores: list[float] = []
    forced_bad: list[bool] = []
    env_boosted: list[bool] = []
    reasons: list[str] = []
    tag_labels: list[str] = []

    for _, row in agg.iterrows():
        name = str(row["스킬명"])
        loc = str(row["위치"])
        cond = str(row["조건"])
        scope_text = str(row.get("적용범위", ""))
        effect = str(row["효과"])
        role = str(row["역할"])
        kind = str(row["종류"])
        early = float(row["초반"])
        mid = float(row["중반"])
        final = float(row["종반"])
        accel = float(row["가속도"]) if pd.notna(row["가속도"]) else 0.0
        speed = max(
            float(row["목표속도"]) if pd.notna(row["목표속도"]) else 0.0,
            float(row["현재속도"]) if pd.notna(row["현재속도"]) else 0.0,
        )
        styles = list(row["styles"]) if isinstance(row["styles"], list) else []
        dists = list(row["dists"]) if isinstance(row["dists"], list) else []
        surfaces = list(row["surfaces"]) if isinstance(row["surfaces"], list) else []
        card_cnt = int(row.get("카드수", 0))

        if not styles:
            styles = [s for s in STYLES if s in f"{name} {cond}"]

        env_matched, env_mismatched, env_tags = _evaluate_env_match(
            name=name,
            cond=cond,
            scope_text=scope_text,
            dists=dists,
            surfaces=surfaces,
            profile=profile,
        )
        tag_labels.append(_format_tag_label(styles, dists, surfaces, env_tags if env_matched else None))

        reason_tags: list[str] = []
        hard_disqualify = False
        is_env_priority = False

        # 1) 위상 은닉 가중치 기본 점수
        score = early * ne + mid * nm + final * nf

        # 2) 지형 불발 체크
        is_uphill_skill = ("오르막" in loc) or ("up_slope" in loc) or ("오르막" in name)
        is_downhill_skill = (
            ("내리막" in loc) or ("down_slope" in loc) or ("내리막" in name)
            or ("직활강" in name) or ("다운힐" in name)
        )
        is_corner_skill = (
            ("코너" in loc) or ("corner" in loc) or ("코너" in name)
            or ("곡선" in name) or ("호선" in name)
        )
        is_final_corner = ("최종코너" in loc) or ("is_finalcorner" in loc) or ("최종코너" in name)
        is_straight_skill = ("직선" in loc) or ("straight" in loc) or ("직선" in name)

        if is_uphill_skill and not has_uphill:
            hard_disqualify = True
            score *= 0.15
            reason_tags.append("선택 코스 오르막 없음")
        elif is_downhill_skill and not has_downhill:
            hard_disqualify = True
            score *= 0.15
            reason_tags.append("선택 코스 내리막 없음")
        elif is_corner_skill and not has_corner:
            hard_disqualify = True
            score *= 0.15
            reason_tags.append("선택 코스 코너 없음")

        # 3) 경기장·방향·계절·날씨·거리·환경 및 각질 불일치 체크
        if env_mismatched:
            hard_disqualify = True
            score *= 0.15
            reason_tags.append(f"환경 불일치({'·'.join(env_tags[:2])})")

        if styles:
            if selected_style not in styles:
                hard_disqualify = True
                score *= 0.25
                reason_tags.append(f"타 각질 전용({'·'.join(styles)})")
            else:
                score += 13.0
                reason_tags.append(f"{selected_style} 특화")

        # 4) 경기장·방향·계절·날씨·거리·환경 일치 시 가중치 무시 후 최상위 추천도 부여
        if not hard_disqualify and env_matched:
            is_env_priority = True
            # 위상 가중치(ne/nm/nf)를 완전히 무시하고 최상단 필수 등급 점수(118점+)로 직행
            score = 118.0 + 6.0 * min(len(env_tags), 3)
            reason_tags.insert(0, f"🎯 환경 일치({'·'.join(env_tags[:3])})")

        # 5) 지형 시너지 & 효과 계열 가중치
        if not hard_disqualify:
            if is_final_corner and final_corner_overlap:
                score += 12.0
                reason_tags.append("최종코너 종반 연결")
            elif is_corner_skill and corner_cnt >= 4:
                score += 6.0
                reason_tags.append("다코너 효율")
            if is_straight_skill and final_straight_len >= 450.0:
                score += 6.0
                reason_tags.append("긴 최종직선 적합")
            if is_uphill_skill and bool(profile["uphill_in_final"]) and final >= 40.0:
                score += 8.0
                reason_tags.append("종반 오르막 시너지")
            if is_downhill_skill and bool(profile["downhill_in_mid"]) and mid >= 50.0:
                score += 7.0
                reason_tags.append("중반 내리막 시너지")

            if not is_unique_mode:
                is_accel = ("가속" in effect) or (accel > 0)
                is_speed = ("속도" in effect) or (speed > 0)
                if "패시브" in effect and is_env_priority:
                    score += 12.0
                    reason_tags.append("상시 능력치 보정")
                elif "지구력 회복" in effect:
                    if dist_class == "장거리":
                        score += 15.0
                        reason_tags.append("장거리 회복 핵심")
                    elif dist_class == "중거리":
                        score += 6.0
                        reason_tags.append("중거리 스태미나 보조")
                    else:
                        score -= 10.0
                        reason_tags.append("단·마일 회복 과잉")
                elif "디버프" in effect:
                    score -= 14.0
                    reason_tags.append("특수 디버프")
                elif is_accel:
                    if final >= 45.0:
                        bonus = 20.0 if mode == MODE_CM else 13.0
                        score += bonus + min(accel * 12.0, 6.0)
                        reason_tags.append("종반 핵심 가속")
                    elif early >= 70.0 and selected_style == "도주":
                        score += 14.0
                        reason_tags.append("도주 초반 가속")
                    elif final < 20.0 and not is_env_priority:
                        score -= 10.0
                        reason_tags.append("종반 외 가속")
                    else:
                        score += 6.0
                        reason_tags.append("복합 구간 가속")
                elif is_speed:
                    if mode == MODE_LOH and mid >= 50.0:
                        score += 13.0 + min(speed * 10.0, 5.0)
                        reason_tags.append("LOH 중반 위치선정")
                    elif mode == MODE_CM and final >= 45.0:
                        score += 12.0 + min(speed * 10.0, 5.0)
                        reason_tags.append("CM 종반 속도")
                    else:
                        score += 8.0 + min(speed * 8.0, 4.0)
                        reason_tags.append("범용 속도 보강")
                else:
                    score += 4.0

                if card_cnt > 0:
                    score += min(card_cnt * 0.15, 2.5)
            else:
                if "고유기" in kind:
                    score += 9.0
                    reason_tags.append("고유기")
                elif "진화" in kind:
                    score += 7.0
                    reason_tags.append("진화 스킬")

                if mode == MODE_CM:
                    if final >= 80.0:
                        score += 16.0
                        reason_tags.append("CM 종반 집중")
                    elif final >= 50.0:
                        score += 10.0
                        reason_tags.append("CM 종반 우세")
                    elif mid >= 80.0:
                        score += 5.0
                        reason_tags.append("중반 전개 보조")
                    elif early >= 80.0 and not is_env_priority:
                        score -= 8.0 if selected_style != "도주" else 0.0
                        reason_tags.append("초반 편중")
                else:
                    if mid >= 80.0:
                        score += 16.0
                        reason_tags.append("LOH 중반 집중")
                    elif mid >= 50.0:
                        score += 10.0
                        reason_tags.append("LOH 중반 우세")
                    elif final >= 80.0:
                        score += 6.0
                        reason_tags.append("종반 스퍼트 보강")
                    elif early >= 80.0 and not is_env_priority:
                        score += 2.0 if selected_style == "도주" else -4.0
                        reason_tags.append("초반 선점")

                if "phase_firsthalf" in loc and final >= 80.0:
                    score += 7.0
                    reason_tags.append("종반 전반 최속 발동")

            score += min(float(row["코스수"]) * 0.10, 2.5)

        scores.append(round(score, 2))
        forced_bad.append(hard_disqualify)
        env_boosted.append(is_env_priority)
        reasons.append(" · ".join(reason_tags[:3]) if reason_tags else role)

    agg["추천 점수"] = scores
    agg["_forced_bad"] = forced_bad
    agg["_env_boosted"] = env_boosted
    agg["추천 근거"] = reasons
    agg["적용 태그"] = tag_labels

    # 레어 / 일반 / 고유·진화 각 카테고리 내부에서 독립적으로 4단계 등급 산정
    valid_scores = agg.loc[~agg["_forced_bad"], "추천 점수"]
    if len(valid_scores) >= 4:
        t_must = float(valid_scores.quantile(0.78))
        t_rec = float(valid_scores.quantile(0.46))
        t_good = float(valid_scores.quantile(0.18))
    elif len(valid_scores) > 0:
        t_must = float(valid_scores.max())
        t_rec = float(valid_scores.median())
        t_good = float(valid_scores.min())
    else:
        t_must = t_rec = t_good = 999.0

    tiers: list[str] = []
    builtin_flags: list[bool] = []
    for _, row in agg.iterrows():
        sc = float(row["추천 점수"])
        name = str(row["스킬명"])
        is_builtin_rare = _is_character_builtin_rare(name, row.get("등급", ""))
        builtin_flags.append(is_builtin_rare)
        if bool(row["_forced_bad"]):
            tier = "비추"
        elif bool(row["_env_boosted"]) and sc >= 86.0:
            # 경기장·방향·날씨·거리·환경 일치 스킬은 가중치 무시 후 필수/추천 상위로 우선 배치
            tier = "필수" if sc >= max(t_rec, 88.0) else "추천"
        elif sc >= t_must and sc >= 52.0:
            tier = "필수"
        elif sc >= t_rec and sc >= 40.0:
            tier = "추천"
        elif sc >= t_good and sc >= 28.0:
            tier = "있으면 좋음"
        else:
            tier = "비추"
        # 캐릭터 내장 레어 스킬은 '있으면 좋음'을 상한으로 캡 (비추는 유지)
        if is_builtin_rare and tier in ("필수", "추천"):
            tier = "있으면 좋음"
        tiers.append(tier)

    agg["추천 등급"] = tiers
    # 캐릭터 내장 레어 스킬은 근거 문구에도 표시해 하향 이유를 알 수 있게 한다.
    if any(builtin_flags):
        builtin_mask = pd.Series(builtin_flags, index=agg.index)
        agg.loc[builtin_mask, "추천 근거"] = (
            agg.loc[builtin_mask, "추천 근거"].astype(str) + " · 캐릭터 내장 스킬"
        )
    agg["등급 배지"] = agg["추천 등급"].map(SKILL_TIER_BADGE)
    agg["_tier_rank"] = agg["추천 등급"].map(SKILL_TIER_RANK).fillna(9).astype(int)

    agg = agg.sort_values(["_tier_rank", "추천 점수"], ascending=[True, False]).reset_index(drop=True)
    return agg


# -----------------------------------------------------------------------------
# 7. 획득 가능 서포트카드 이미지 리스트 모달 (@st.dialog)
# -----------------------------------------------------------------------------
@st.dialog("🃏 획득 가능한 서포트카드", width="large")
def show_support_cards_dialog(
    skill_name: str,
    cards: list[dict[str, str]],
    tier_badge: str,
    tag_label: str,
    reason: str,
) -> None:
    st.markdown(f"### {skill_name}")
    st.caption(f"{tier_badge} · 태그 **{tag_label}** · {reason} · 총 **{len(cards)}장**")

    present_types = [t for t in CARD_TYPE_ORDER if any(c["타입"] == t for c in cards)]
    if len(present_types) > 1:
        type_choice = st.pills(
            "카드 타입",
            options=["전체"] + present_types,
            default="전체",
            selection_mode="single",
            key=f"dlg_type_{_norm_skill(skill_name)}",
            label_visibility="collapsed",
        )
        type_choice = type_choice or "전체"
    else:
        type_choice = "전체"

    shown_cards = cards if type_choice == "전체" else [c for c in cards if c["타입"] == type_choice]
    if not shown_cards:
        st.info("선택한 타입의 서포트카드가 없습니다.")
        return

    cols_per_row = 4
    for start in range(0, len(shown_cards), cols_per_row):
        row_cards = shown_cards[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, card in zip(cols, row_cards):
            t_color = CARD_TYPE_COLOR.get(card["타입"], "#475467")
            with col:
                st.markdown(
                    f"""
                    <div class="scard-box">
                      <div class="scard-img-wrap">
                        <img src="{_escape_html(card['이미지'])}"
                             alt="{_escape_html(card['카드명'])}"
                             loading="lazy" decoding="async"
                             referrerpolicy="no-referrer" />
                        <span class="scard-type" style="background:{t_color};">
                          {_escape_html(card['타입'])}
                        </span>
                      </div>
                      <div class="scard-title">{_escape_html(card['카드명'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# -----------------------------------------------------------------------------
# 8. 사이드바 (깔끔한 4버튼 2×2 작전 필터 · 가중치 튜닝 없음)
# -----------------------------------------------------------------------------
def _apply_loh_preset() -> None:
    """🎯 12월 LOH 프리셋: 삿포로 2600m 잔디 · 여름 · 맑음 · 양호 · LOH."""
    st.session_state["venue_sel"] = "삿포로"
    st.session_state["surface_sel"] = "잔디"
    st.session_state["distance_sel"] = 2600
    st.session_state["season_sel"] = "여름"
    st.session_state["weather_sel"] = "맑음"
    st.session_state["ground_sel"] = "양호"
    st.session_state["mode_sel"] = MODE_LOH
    if st.session_state.get("style_pills") not in STYLES:
        st.session_state["style_pills"] = "선행"


def _apply_cm_preset() -> None:
    """🎯 1월 챔피언스 미팅 프리셋: 교토 2000m 잔디 · 가을 · 맑음 · 양호 · CM."""
    st.session_state["venue_sel"] = "교토"
    st.session_state["surface_sel"] = "잔디"
    st.session_state["distance_sel"] = 2000
    st.session_state["season_sel"] = "가을"
    st.session_state["weather_sel"] = "맑음"
    st.session_state["ground_sel"] = "양호"
    st.session_state["mode_sel"] = MODE_CM
    if st.session_state.get("style_pills") not in STYLES:
        st.session_state["style_pills"] = "선행"


def _course_label(row: pd.Series) -> str:
    return (
        f"코스ID {int(row['코스ID'])} · "
        f"코너 {int(row['코너 수'])} / 직선 {int(row['직선 수'])}"
    )


def render_sidebar(
    courses: pd.DataFrame,
    combo_count: int,
    card_count: int,
) -> dict[str, object]:
    st.sidebar.markdown('<div class="sb-brand">🏇 레이스 전략 설정</div>', unsafe_allow_html=True)
    st.sidebar.caption("코스·환경·모드·작전에 맞춰 내부 가중치가 자동 조정됩니다.")

    st.sidebar.button(
        "Upcoming: 12월 LOH 프리셋",
        on_click=_apply_loh_preset,
        type="primary",
        width="stretch",
        help="삿포로 2600m · 잔디 · 여름 · 맑음 · 양호 · LOH 조건으로 한 번에 전환합니다.",
    )
    st.sidebar.button(
        "Upcoming: 1월 챔피언스 미팅 프리셋",
        on_click=_apply_cm_preset,
        type="primary",
        width="stretch",
        help="교토 2000m · 잔디 · 가을 · 맑음 · 양호 · 챔피언스 미팅 조건으로 한 번에 전환합니다.",
    )

    st.sidebar.markdown('<div class="sb-sec">01 · 코스 · 환경 선택</div>', unsafe_allow_html=True)

    venues = [v for v in VENUE_ORDER if v in set(courses["경기장"])]
    venues += sorted(set(courses["경기장"]) - set(venues))
    if not venues:
        st.sidebar.error("코스DB에서 경기장을 찾을 수 없습니다.")
        st.stop()

    if st.session_state.get("venue_sel") not in venues:
        st.session_state["venue_sel"] = venues[0]

    venue = st.sidebar.selectbox("경기장", venues, key="venue_sel")

    venue_df = courses[courses["경기장"] == venue]
    surface_candidates = [s for s in ["잔디", "더트"] if s in set(venue_df["노면"])]
    surface_candidates += sorted(set(venue_df["노면"]) - set(surface_candidates))
    if not surface_candidates:
        st.sidebar.error(f"{venue}의 노면 데이터가 없습니다.")
        st.stop()

    if st.session_state.get("surface_sel") not in surface_candidates:
        st.session_state["surface_sel"] = surface_candidates[0]

    surface = st.sidebar.selectbox("노면", surface_candidates, key="surface_sel")

    course_pool = venue_df[venue_df["노면"] == surface]
    distances = sorted(int(x) for x in course_pool["거리(m)"].dropna().unique())
    if not distances:
        st.sidebar.error(f"{venue} {surface}의 거리 데이터가 없습니다.")
        st.stop()

    if st.session_state.get("distance_sel") not in distances:
        st.session_state["distance_sel"] = min(distances, key=lambda d: abs(d - 2400))

    distance = st.sidebar.selectbox(
        "거리",
        distances,
        format_func=lambda value: f"{value:,}m",
        key="distance_sel",
    )

    matches = course_pool[course_pool["거리(m)"] == distance].copy()
    if matches.empty:
        st.sidebar.error("선택한 조건에 해당하는 코스가 없습니다.")
        st.stop()

    if len(matches) > 1:
        label_map = {int(row["코스ID"]): _course_label(row) for _, row in matches.iterrows()}
        choice_key = f"course_choice_{venue}_{surface}_{distance}"
        course_ids = sorted(label_map.keys())
        selected_id = st.sidebar.selectbox(
            "동일 조건 코스 선택",
            course_ids,
            format_func=lambda cid: label_map[int(cid)],
            key=choice_key,
        )
        course = matches[matches["코스ID"] == selected_id].iloc[0]
    else:
        course = matches.iloc[0]

    # 계절 / 날씨 / 환경(마장 상태) 선택
    if st.session_state.get("season_sel") not in SEASONS:
        st.session_state["season_sel"] = "봄"
    if st.session_state.get("weather_sel") not in WEATHERS:
        st.session_state["weather_sel"] = "맑음"
    if st.session_state.get("ground_sel") not in GROUNDS:
        st.session_state["ground_sel"] = "양호"

    env_c1, env_c2 = st.sidebar.columns(2)
    with env_c1:
        season = st.selectbox("계절", SEASONS, key="season_sel")
    with env_c2:
        weather = st.selectbox("날씨", WEATHERS, key="weather_sel")
    ground = st.sidebar.selectbox("환경 (마장 상태)", GROUNDS, key="ground_sel")

    direction = get_course_direction(int(course["코스ID"]), str(course["경기장"]))
    basis_lbl = "근간" if int(course["거리(m)"]) % 400 == 0 else "비근간"
    st.sidebar.caption(
        f"코스ID **{int(course['코스ID'])}** · {course['경기장']} {course['노면']} "
        f"{int(course['거리(m)']):,}m ({course['거리구분']}·{basis_lbl}) · "
        f"**{direction}** · **{season}·{weather}·{ground}**"
    )

    st.sidebar.markdown('<div class="sb-sec">02 · 레이스 모드</div>', unsafe_allow_html=True)
    if st.session_state.get("mode_sel") not in (MODE_CM, MODE_LOH):
        st.session_state["mode_sel"] = MODE_CM

    mode = st.sidebar.radio(
        "레이스 모드",
        [MODE_CM, MODE_LOH],
        key="mode_sel",
        label_visibility="collapsed",
    )

    st.sidebar.markdown('<div class="sb-sec">03 · 작전(각질)</div>', unsafe_allow_html=True)
    if st.session_state.get("style_pills") not in STYLES:
        st.session_state["style_pills"] = "선행"

    selected_style = st.sidebar.pills(
        "작전(각질)",
        options=STYLES,
        selection_mode="single",
        required=True,
        key="style_pills",
        label_visibility="collapsed",
        width="stretch",
    )
    selected_style = str(selected_style or "선행")
    st.sidebar.caption(f"현재 작전: **{selected_style}** 기준 자동 분석")

    st.sidebar.divider()
    st.sidebar.caption(
        f"코스 **{len(courses)}** · 조합 **{combo_count:,}** · 서포트카드 **{card_count}**"
    )

    return {
        "course": course,
        "mode": mode,
        "selected_style": selected_style,
        "season": str(season),
        "weather": str(weather),
        "ground": str(ground),
    }


# -----------------------------------------------------------------------------
# 9. 헤더 & 통합 디자인 CSS
# -----------------------------------------------------------------------------
def render_header(
    course: pd.Series,
    mode: str,
    selected_style: str,
    profile: dict[str, object],
) -> None:
    distance = int(course["거리(m)"])
    final_start = distance * 2 / 3
    course_id = int(course["코스ID"])
    season = str(profile.get("season", "봄"))
    weather = str(profile.get("weather", "맑음"))
    ground = str(profile.get("ground", "양호"))
    traits = profile.get("traits") or []
    trait_badges = "".join(
        f'<span class="badge badge-trait">{_escape_html(t)}</span>'
        for t in traits[:3]
    )

    hero_art_html = ""
    if HERO_ART_ENABLED:
        for _filename in HERO_ART_FILES:
            _uri = _load_hero_art_uri(_filename)
            if _uri:
                hero_art_html = f'<img class="hero-art" src="{_uri}" alt="" aria-hidden="true" />'
                break

    st.markdown(
        f"""
        <div class="hero">
          {hero_art_html}
          <div class="hero-kicker">UMAMUSUME RACE STRATEGY ENGINE</div>
          <div class="hero-title">🏇 우마무스메 승률 최적화 대시보드</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="badge-row">
          <span class="badge badge-primary">코스ID {course_id}</span>
          <span class="badge">{_escape_html(course['경기장'])} · {_escape_html(course['노면'])} · {distance:,}m</span>
          <span class="badge">{_escape_html(course['거리구분'])}</span>
          <span class="badge">환경: {_escape_html(season)} · {_escape_html(weather)} · {_escape_html(ground)}</span>
          <span class="badge">종반 시작 {final_start:,.0f}m</span>
          <span class="badge">{_escape_html(MODE_SHORT.get(mode, mode))}</span>
          <span class="badge badge-style">작전: {_escape_html(selected_style)}</span>
          {trait_badges}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_css() -> None:
    st.markdown(
        """
        <style>
          .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.8rem;
            max-width: 1380px;
          }

          /* ---- 사이드바 정돈 ---- */
          section[data-testid="stSidebar"] {
            background: #F8FAFC;
            border-right: 1px solid #E2E8F0;
          }
          .sb-brand {
            font-size: 1.08rem;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 2px;
          }
          .sb-sec {
            font-size: 0.74rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #475569;
            text-transform: uppercase;
            margin: 14px 0 6px 0;
            padding-top: 10px;
            border-top: 1px solid #E2E8F0;
          }
          section[data-testid="stSidebar"] button[kind="primary"] {
            background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%);
            border: none;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.55rem 0.75rem;
            box-shadow: 0 4px 12px rgba(29, 78, 216, 0.22);
          }
          section[data-testid="stSidebar"] button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1E40AF 0%, #1D4ED8 100%);
          }

          /* 사이드바 작전(각질) 4버튼 정확한 2×2 균등 격자 (radiogroup 직접 타겟) */
          .st-key-style_pills div[data-testid="stButtonGroup"] {
            display: block !important;
            width: 100% !important;
          }
          .st-key-style_pills div[role="radiogroup"] {
            display: grid !important;
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
            gap: 8px !important;
            width: 100% !important;
          }
          .st-key-style_pills div[role="radiogroup"] button {
            width: 100% !important;
            min-height: 40px !important;
            justify-content: center !important;
            font-size: 0.86rem !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            border: 1px solid #CBD5E1 !important;
            background: #FFFFFF !important;
            color: #334155 !important;
            margin: 0 !important;
            transition: all 0.14s ease !important;
          }
          .st-key-style_pills div[role="radiogroup"] button:hover {
            border-color: #2563EB !important;
            color: #1D4ED8 !important;
            background: #EFF6FF !important;
          }
          .st-key-style_pills div[role="radiogroup"] button[aria-checked="true"],
          .st-key-style_pills div[role="radiogroup"] button[kind="pillsActive"] {
            background: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            box-shadow: 0 3px 10px rgba(29, 78, 216, 0.24) !important;
          }

          /* ---- 메인 헤더 & 상태 배지 ---- */
          .hero {
            position: relative;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            justify-content: center;
            min-height: 132px;
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
            color: #FFFFFF;
            padding: 22px 26px;
            border-radius: 16px;
            margin-bottom: 12px;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.14);
          }
          /* 히어로 오른쪽 아트 — HERO_ART_ENABLED=False면 이미지가 렌더되지 않습니다. */
          .hero-art {
            position: absolute;
            top: 0;
            right: 0;
            width: 34%;
            height: 100%;
            object-fit: cover;
            object-position: 50% 34%;
            opacity: 0.54;
            filter: saturate(0.95) brightness(0.92);
            -webkit-mask-image: linear-gradient(to left, #000 48%, transparent 100%);
            mask-image: linear-gradient(to left, #000 48%, transparent 100%);
            pointer-events: none;
          }
          .hero-kicker,
          .hero-title {
            position: relative;
            z-index: 1;
          }
          .hero-title {
            max-width: 82%;
          }
          @media (max-width: 900px) {
            .hero-art { width: 55%; opacity: 0.38; }
            .hero-title { max-width: 78%; }
          }
          @media (max-width: 640px) {
            .hero-art { width: 60%; opacity: 0.22; }
            .hero-title { max-width: 100%; }
          }
          /* 메인 탭 네비게이션 — 기존 탭과 유사한 밑줄형 */
          .st-key-main_nav div[role="radiogroup"] {
            gap: 2px;
            border-bottom: 1px solid #E2E8F0;
          }
          .st-key-main_nav div[role="radiogroup"] button {
            background: transparent !important;
            border: none !important;
            border-radius: 0 !important;
            border-bottom: 2px solid transparent !important;
            color: #475569 !important;
            font-weight: 700 !important;
            box-shadow: none !important;
            padding: 0.55rem 0.8rem !important;
          }
          .st-key-main_nav div[role="radiogroup"] button[aria-checked="true"] {
            color: #B91C1C !important;
            border-bottom-color: #B91C1C !important;
          }
          .st-key-main_nav div[role="radiogroup"] button:hover {
            color: #1D4ED8 !important;
          }
          .hero-kicker {
            font-size: 0.70rem;
            letter-spacing: 0.18em;
            opacity: 0.76;
            font-weight: 700;
          }
          .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1.25;
            margin-top: 4px;
          }
          .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin: 0 0 16px 0;
          }
          .badge {
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 4px 11px;
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
          }
          .badge-primary {
            background: #1D4ED8;
            color: #FFFFFF;
            border-color: #1D4ED8;
          }
          .badge-style {
            background: #FEF3C7;
            color: #92400E;
            border-color: #FCD34D;
          }
          .badge-trait {
            background: #EFF6FF;
            color: #1E40AF;
            border-color: #BFDBFE;
          }

          /* ---- 탭 & 버튼 그룹 통일 스타일 ---- */
          div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 700 !important;
            font-size: 0.92rem !important;
            padding: 10px 16px !important;
          }
          div[data-testid="stButtonGroup"] button {
            border-radius: 9px !important;
            font-weight: 600 !important;
          }
          div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
          div[data-testid="stButtonGroup"] button[kind="pillsActive"] {
            background: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
            color: #FFFFFF !important;
          }

          /* ---- KPI 카드 ---- */
          div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 12px 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
          }
          div[data-testid="stMetricLabel"] {
            color: #64748B;
            font-size: 0.78rem;
            white-space: normal;
          }
          div[data-testid="stMetricValue"] {
            font-size: 1.42rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.22;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere;
          }
          div[data-testid="stMetricValue"] > div,
          div[data-testid="stMetricValue"] * {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere;
          }

          /* ---- 추천 조합 TOP 3 카드 ---- */
          .rec-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1D4ED8;
            border-radius: 14px;
            padding: 16px 18px;
            height: 100%;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
            transition: transform 0.14s ease, box-shadow 0.14s ease;
          }
          .rec-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.09);
          }
          .rec-card.rank-1 { border-top-color: #DC2626; }
          .rec-card.rank-2 { border-top-color: #2563EB; }
          .rec-card.rank-3 { border-top-color: #0D9488; }
          .rec-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
          }
          .rec-rank {
            font-size: 0.74rem;
            font-weight: 700;
            padding: 3px 9px;
            border-radius: 999px;
            background: #EFF6FF;
            color: #1D4ED8;
          }
          .rec-card.rank-1 .rec-rank { background: #FEF2F2; color: #B91C1C; }
          .rec-card.rank-3 .rec-rank { background: #F0FDFA; color: #0F766E; }
          .rec-score { font-size: 0.86rem; font-weight: 800; color: #0F172A; }
          .rec-name { font-size: 1.10rem; font-weight: 800; color: #0F172A; line-height: 1.25; }
          .rec-outfit { font-size: 0.82rem; color: #475569; margin-bottom: 10px; }
          .rec-meta { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 10px; }
          .rec-chip {
            font-size: 0.72rem;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 6px;
            background: #F1F5F9;
            color: #334155;
          }
          .rec-skills {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 9px 11px;
            font-size: 0.79rem;
            line-height: 1.55;
            color: #1E293B;
          }
          .rec-skills b { color: #475569; }

          /* ---- 공용 스킬 리스트 & 호버 '획득 가능한 카드 보기' ---- */
          .skill-list-head {
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748B;
            padding: 6px 4px;
            border-bottom: 2px solid #E2E8F0;
            margin-bottom: 4px;
          }
          div[class*="st-key-card_btn_"] button[data-testid^="stBaseButton-"] {
            position: relative !important;
            width: 100% !important;
            min-height: 40px !important;
            justify-content: flex-start !important;
            text-align: left !important;
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 10px !important;
            padding: 7px 14px !important;
            color: #0F172A !important;
            font-size: 0.86rem !important;
            font-weight: 700 !important;
            transition: all 0.15s ease !important;
            overflow: hidden !important;
          }
          div[class*="st-key-card_btn_"] button[data-testid^="stBaseButton-"] * {
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
          }
          div[class*="st-key-card_btn_"] button[data-testid^="stBaseButton-"]:hover {
            background: #EFF6FF !important;
            border-color: #2563EB !important;
            color: #1E40AF !important;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.14) !important;
          }
          div[class*="st-key-card_btn_"] button[data-testid^="stBaseButton-"]:hover::after {
            content: "🃏 획득 가능한 카드 보기";
            position: absolute;
            right: 6px;
            top: 50%;
            transform: translateY(-50%);
            background: #1D4ED8;
            color: #FFFFFF;
            font-size: 0.70rem;
            font-weight: 700;
            padding: 3px 9px;
            border-radius: 999px;
            white-space: nowrap;
            pointer-events: none;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.18);
          }
          .skill-static-box {
            min-height: 42px;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 8px 12px;
            font-size: 0.86rem;
            font-weight: 700;
            color: #334155;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
          }
          .skill-unreg {
            font-size: 0.70rem;
            font-weight: 600;
            color: #94A3B8;
            white-space: nowrap;
          }
          .skill-meta-row {
            font-size: 0.79rem;
            color: #475569;
            line-height: 1.45;
            word-break: keep-all;
          }
          /* 한 행의 태그·발동구간·근거를 하나의 그리드 블록으로 묶어 렌더링 비용을 줄입니다. */
          .skill-detail-grid {
            display: grid;
            grid-template-columns: 1.4fr 1.2fr 1.8fr;
            gap: 14px;
            align-items: center;
          }
          .skill-detail-grid.skill-list-head {
            font-size: 0.72rem;
            font-weight: 800;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.02em;
          }
          @media (max-width: 900px) {
            .skill-detail-grid {
              grid-template-columns: 1fr;
              gap: 6px;
            }
          }
          .skill-tag-pill {
            display: inline-block;
            background: #EFF6FF;
            color: #1E40AF;
            border: 1px solid #DBEAFE;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 6px;
            margin-right: 4px;
          }
          .phase-mini-bar {
            display: flex;
            height: 7px;
            width: 100%;
            border-radius: 999px;
            overflow: hidden;
            background: #E2E8F0;
          }
          .phase-mini-lbl {
            font-size: 0.70rem;
            color: #64748B;
            margin-top: 3px;
          }
          /* 각질·거리 집중 구간 합산 상위 10 비교 테이블 */
          .phase-rank-table-wrap {
            overflow-x: auto;
            margin: 6px 0 12px 0;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
          }
          .phase-rank-table {
            width: 100%;
            border-collapse: collapse;
            background: #FFFFFF;
            font-size: 0.80rem;
          }
          .phase-rank-table th {
            background: #F8FAFC;
            color: #475569;
            font-weight: 800;
            text-align: left;
            padding: 9px 10px;
            border-bottom: 1px solid #E2E8F0;
            white-space: nowrap;
          }
          .phase-rank-table td {
            padding: 7px 10px;
            border-bottom: 1px solid #F1F5F9;
            vertical-align: middle;
          }
          .phase-rank-table tbody tr:last-child td {
            border-bottom: none;
          }
          .phase-rank-table .rank-no {
            width: 44px;
            text-align: center;
            color: #64748B;
            font-weight: 800;
          }
          .phase-rank-table .rank-name {
            font-weight: 700;
            color: #1E293B;
            white-space: nowrap;
          }
          .phase-rank-table .rank-score {
            font-weight: 800;
            color: #1D4ED8;
            white-space: nowrap;
          }
          .phase-rank-table .phase-cell {
            min-width: 82px;
          }
          .phase-rank-table .phase-cell-top {
            font-size: 0.72rem;
            font-weight: 700;
            color: #475569;
            margin-bottom: 3px;
            font-variant-numeric: tabular-nums;
          }
          .phase-rank-table .phase-cell-track {
            height: 6px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
          }
          .phase-rank-table .phase-cell-track div {
            height: 100%;
            border-radius: 999px;
          }
          /* 패시브 스킬은 발동 구간 대신 '출발 시 (패시브)' 표기 */
          .skill-passive-lbl {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 5px 10px;
            font-size: 0.76rem;
            font-weight: 700;
            color: #334155;
            white-space: nowrap;
          }
          .skill-passive-tag {
            color: #64748B;
            font-weight: 700;
          }
          .skill-row-sep {
            border-bottom: 1px solid #F1F5F9;
            margin: 2px 0 4px 0;
          }

          /* ---- 서포트카드 이미지 갤러리 모달 ---- */
          .scard-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            overflow: hidden;
            margin-bottom: 12px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
            transition: transform 0.14s ease, box-shadow 0.14s ease;
          }
          .scard-box:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.12);
          }
          .scard-img-wrap {
            position: relative;
            background: #F8FAFC;
            text-align: center;
            padding: 8px 8px 4px 8px;
          }
          .scard-img-wrap img {
            width: 100%;
            max-width: 170px;
            height: auto;
            border-radius: 8px;
            display: block;
            margin: 0 auto;
          }
          .scard-type {
            position: absolute;
            top: 10px;
            left: 10px;
            color: #FFFFFF;
            font-size: 0.69rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 999px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
          }
          .scard-title {
            padding: 8px 10px 10px 10px;
            font-size: 0.77rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.35;
            min-height: 44px;
          }

          /* ---- 스킬 덱 시뮬레이터 & 6장 편성 카드 ---- */
          div[class*="st-key-deck_add_"] button[data-testid^="stBaseButton-"] {
            min-height: 36px !important;
            border-radius: 9px !important;
            font-size: 0.76rem !important;
            font-weight: 700 !important;
            padding: 4px 6px !important;
          }
          div[class*="st-key-deck_add_"] button[data-testid^="stBaseButton-"] * {
            white-space: nowrap !important;
            overflow: visible !important;
            text-overflow: clip !important;
          }
          .deck-banner {
            background: linear-gradient(90deg, #EFF6FF 0%, #F8FAFC 100%);
            border: 1px solid #BFDBFE;
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 12px;
            font-size: 0.84rem;
            color: #1E3A8A;
            font-weight: 600;
          }
          /* ---- 레이스 모드별 안정권 배지 ---- */
          .safety-badge {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
            margin: 4px 0 16px 0;
            padding: 11px 16px;
            border-radius: 12px;
            background: linear-gradient(90deg, #ECFDF5 0%, #F0FDF4 55%, #FEFCE8 100%);
            border: 1px solid #A7F3D0;
            border-left: 4px solid #059669;
            box-shadow: 0 2px 8px rgba(5, 150, 105, 0.08);
          }
          .safety-icon {
            font-size: 1.12rem;
            line-height: 1;
          }
          .safety-text {
            font-size: 1.02rem;
            font-weight: 800;
            color: #065F46;
            letter-spacing: -0.01em;
          }
          .safety-sub {
            font-size: 0.78rem;
            font-weight: 600;
            color: #047857;
          }
          .deck-tray-empty {
            background: #F8FAFC;
            border: 2px dashed #CBD5E1;
            border-radius: 14px;
            padding: 28px 20px;
            text-align: center;
            color: #64748B;
            font-size: 0.90rem;
          }
          .form-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            overflow: hidden;
            margin-bottom: 14px;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
            transition: transform 0.14s ease, box-shadow 0.14s ease;
          }
          .form-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
          }
          .form-card-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 6px;
            padding: 8px 12px;
            background: #F8FAFC;
            border-bottom: 1px solid #E2E8F0;
            font-size: 0.73rem;
            font-weight: 800;
            color: #334155;
          }
          .form-card-type {
            color: #FFFFFF;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.70rem;
            font-weight: 700;
            white-space: nowrap;
            flex-shrink: 0;
          }
          .form-card-body {
            padding: 12px;
            text-align: center;
          }
          .form-card-body img {
            width: 112px;
            height: auto;
            border-radius: 9px;
            display: block;
            margin: 0 auto 9px auto;
            box-shadow: 0 3px 8px rgba(15, 23, 42, 0.14);
          }
          .form-card-name {
            font-size: 0.83rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.35;
            margin-bottom: 8px;
            word-break: keep-all;
          }
          .form-card-chips {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 4px;
          }
          .form-skill-chip {
            display: inline-block;
            background: #DCFCE7;
            color: #166534;
            border: 1px solid #BBF7D0;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 6px;
            white-space: nowrap;
          }
          .form-skill-bonus {
            display: inline-block;
            background: #EFF6FF;
            color: #1E40AF;
            border: 1px solid #DBEAFE;
            font-size: 0.70rem;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 6px;
            white-space: nowrap;
          }
          div[class*="st-key-deck_rm_"] button[data-testid^="stBaseButton-"] {
            width: 100% !important;
            justify-content: space-between !important;
            border-radius: 9px !important;
            font-size: 0.80rem !important;
            font-weight: 700 !important;
            padding: 6px 11px !important;
          }
          div[class*="st-key-deck_rm_"] button[data-testid^="stBaseButton-"] * {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
          }
          .diag-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 12px 14px;
            font-size: 0.83rem;
            line-height: 1.65;
            color: #1E293B;
          }

          /* ---- GameTora 세부 경기장·코스 이미지 패널 ---- */
          .gt-venue-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px;
            text-align: center;
            height: 100%;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
          }
          .gt-venue-card img {
            width: 100%;
            max-width: 190px;
            height: auto;
            border-radius: 10px;
            display: block;
            margin: 0 auto 10px auto;
          }
          .gt-venue-title {
            font-size: 0.96rem;
            font-weight: 800;
            color: #0F172A;
            margin-bottom: 4px;
          }
          .gt-venue-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-bottom: 10px;
          }
          .gt-link-btn {
            display: inline-block;
            background: #EFF6FF;
            color: #1D4ED8 !important;
            border: 1px solid #BFDBFE;
            border-radius: 8px;
            padding: 5px 11px;
            font-size: 0.76rem;
            font-weight: 700;
            text-decoration: none !important;
            margin: 2px;
          }
          .gt-link-btn:hover {
            background: #DBEAFE;
          }
          .gt-diagram-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px 16px;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
          }
          .gt-diagram-card img {
            width: 100%;
            height: auto;
            border-radius: 10px;
            display: block;
            margin: 0 auto;
          }

          @media (max-width: 1200px) {
            div[data-testid="stMetricValue"] { font-size: 1.38rem; }
          }
          @media (max-width: 640px) {
            .hero-title { font-size: 1.42rem; }
            .hero { padding: 18px; }
          }

          /* ---- 라이트/다크 공통 테마 대응 (color-scheme 기반, 즉시 전환) ---- */
          section[data-testid="stSidebar"] {
            background: light-dark(#F8FAFC, #171614);
            border-right-color: light-dark(#E2E8F0, #2D3748);
          }
          .sb-brand { color: light-dark(#0F172A, #F8FAFC); }
          .sb-sec {
            color: light-dark(#475569, #94A3B8);
            border-top-color: light-dark(#E2E8F0, #334155);
          }
          .st-key-main_nav div[role="radiogroup"] {
            border-bottom-color: light-dark(#E2E8F0, #334155);
          }
          .st-key-main_nav div[role="radiogroup"] button {
            color: light-dark(#475569, #CBD5E1) !important;
          }
          .st-key-main_nav div[role="radiogroup"] button[aria-checked="true"] {
            color: light-dark(#B91C1C, #FCA5A5) !important;
            border-bottom-color: light-dark(#B91C1C, #F87171) !important;
          }
          .st-key-main_nav div[role="radiogroup"] button:hover {
            color: light-dark(#1D4ED8, #93C5FD) !important;
          }
          .skill-list-head {
            color: light-dark(#64748B, #94A3B8);
            border-bottom-color: light-dark(#E2E8F0, #334155);
          }
          .skill-meta-row { color: light-dark(#475569, #CBD5E1); }
          .phase-mini-lbl { color: light-dark(#64748B, #94A3B8); }
          .skill-passive-lbl {
            background: light-dark(#F1F5F9, #1E293B);
            border-color: light-dark(#E2E8F0, #334155);
            color: light-dark(#334155, #E2E8F0);
          }
          .skill-passive-tag { color: light-dark(#64748B, #94A3B8); }
          .skill-row-sep { border-bottom-color: light-dark(#F1F5F9, #334155); }
          .skill-static-box {
            background: light-dark(#F8FAFC, #1E293B);
            border-color: light-dark(#E2E8F0, #334155);
            color: light-dark(#334155, #F1F5F9);
          }
          div[class*="st-key-card_btn_"] button[data-testid^="stBaseButton-"] {
            background: light-dark(#FFFFFF, #1E293B) !important;
            border-color: light-dark(#E2E8F0, #334155) !important;
            color: light-dark(#0F172A, #F1F5F9) !important;
          }
          div[class*="st-key-card_btn_"] button[data-testid^="stBaseButton-"]:hover {
            background: light-dark(#EFF6FF, #1E3A8A) !important;
            border-color: light-dark(#2563EB, #60A5FA) !important;
            color: light-dark(#1E40AF, #DBEAFE) !important;
          }
          div[data-testid="stMetric"] {
            background: light-dark(#FFFFFF, #1E293B) !important;
            border-color: light-dark(#E2E8F0, #334155) !important;
          }
          div[data-testid="stMetricLabel"] {
            color: light-dark(#64748B, #94A3B8) !important;
          }
          div[data-testid="stMetricValue"] {
            color: light-dark(#0F172A, #F8FAFC) !important;
          }
          .coverage-title { color: light-dark(#475569, #CBD5E1) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# 10. Tab 1: 추천 캐릭터 조합 티어표
# -----------------------------------------------------------------------------
def render_tab1(
    scored: pd.DataFrame,
    thresholds: dict[str, float],
    course: pd.Series,
    mode: str,
    selected_style: str,
) -> None:
    st.subheader("🏆 추천 캐릭터 조합 티어표")
    st.caption(
        f"{course['경기장']} {course['노면']} {int(course['거리(m)']):,}m · "
        f"{MODE_SHORT.get(mode, mode)} · 작전 **{selected_style}** · 코스·모드 자동 보정 적용"
    )

    if scored.empty:
        st.warning(f"'{selected_style}' 작전에 해당하는 캐릭터 조합이 없습니다.")
        return

    distinct_best = (
        scored.drop_duplicates(subset=["캐릭터", "승부복"], keep="first")
        .reset_index(drop=True)
    )
    recommended = scored[scored["점수 백분위"] >= 0.75]
    top_row = distinct_best.iloc[0]
    final_ratio = (scored["조합 분류"] == "종반형").mean() * 100
    mid_ratio = (scored["조합 분류"] == "중반형").mean() * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("코스ID", f"{int(course['코스ID'])}")
    k2.metric("추천 조합", f"{len(recommended):,}", help="상위 25%(S·A 티어) 추천 빌드 수")
    k3.metric("1위 추천 캐릭터", str(top_row["캐릭터"]))
    k4.metric("종반형 비율", f"{final_ratio:.1f}%")
    st.caption(
        f"{selected_style} 조합 {len(scored):,}개 빌드(캐릭터·승부복 {len(distinct_best):,}종) · "
        f"1위 승부복: {top_row['승부복']} ({top_row['최종 점수']:.2f}점) · 중반형 {mid_ratio:.1f}%"
    )

    st.divider()

    # ---- 핵심 추천 조합 TOP 3 카드 -------------------------------------------
    st.markdown(f"##### ⭐ {selected_style} 핵심 추천 조합 TOP 3")
    st.caption("선택한 코스·모드·작전 기준으로 가장 경쟁력이 높은 캐릭터·승부복과 각성 스킬 선택 조합입니다.")

    top3 = distinct_best.head(3)
    card_cols = st.columns(len(top3))
    for idx, (_, row) in enumerate(top3.iterrows(), start=1):
        with card_cols[idx - 1]:
            unique_skill = _escape_html(row["고유기"] or "고유기 정보 없음")
            lv3 = _escape_html(row["Lv3 선택"] or "-")
            lv5 = _escape_html(row["Lv5 선택"] or "-")
            st.markdown(
                f"""
                <div class="rec-card rank-{idx}">
                  <div class="rec-top">
                    <span class="rec-rank">TOP {idx} 추천 · {row['티어']}티어</span>
                    <span class="rec-score">{row['최종 점수']:.2f}점</span>
                  </div>
                  <div class="rec-name">{_escape_html(row['캐릭터'])}</div>
                  <div class="rec-outfit">{_escape_html(row['승부복'])}</div>
                  <div class="rec-meta">
                    <span class="rec-chip">{_escape_html(row['조합 분류'])}</span>
                    <span class="rec-chip">{_escape_html(row['작전 태그'])}</span>
                    <span class="rec-chip">중반 {row['중반 근거']:.2f} / 종반 {row['종반 근거']:.2f}</span>
                  </div>
                  <div class="rec-skills">
                    <div><b>고유기</b>: {unique_skill}</div>
                    <div><b>Lv3 선택</b>: {lv3}</div>
                    <div><b>Lv5 선택</b>: {lv5}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # ---- Chart 1: Scatter ---------------------------------------------------
    st.markdown("##### 중반 vs 종반 포지셔닝 맵")
    st.caption(
        "점 크기 = 추천 점수 · 색상 = 조합 분류 · ★ 표시는 핵심 추천 TOP 3 조합 · "
        "보라색 점선은 **점 크기(추천 점수)를 가중치로 반영한 가중 회귀선**입니다."
    )

    scores = scored["최종 점수"].to_numpy(dtype=float)
    score_min, score_max = float(scores.min()), float(scores.max())
    if score_max > score_min:
        marker_sizes = 8.0 + 18.0 * (scores - score_min) / (score_max - score_min)
    else:
        marker_sizes = np.full(len(scores), 13.0)

    hover_cols = [
        "캐릭터", "승부복", "조합 분류", "작전 태그",
        "최종 점수", "Lv3 선택", "Lv5 선택", "고유기", "티어",
    ]
    hover_data = scored[hover_cols].to_numpy()

    fig = go.Figure()
    for class_name in CLASS_ORDER:
        mask = scored["조합 분류"] == class_name
        if not mask.any():
            continue
        sub = scored[mask]
        fig.add_trace(
            go.Scatter(
                x=sub["중반 근거"],
                y=sub["종반 근거"],
                mode="markers",
                name=class_name,
                marker=dict(
                    size=marker_sizes[mask.to_numpy()],
                    color=CLASS_COLORS[class_name],
                    opacity=0.68,
                    line=dict(width=0.6, color="rgba(255,255,255,0.9)"),
                ),
                customdata=hover_data[mask.to_numpy()],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                    "분류: %{customdata[2]} | 작전: %{customdata[3]}<br>"
                    "중반 근거: %{x:.3f} · 종반 근거: %{y:.3f}<br>"
                    "추천 점수: %{customdata[4]:.3f} (%{customdata[8]}티어)<br>"
                    "고유기: %{customdata[7]}<br>"
                    "Lv3: %{customdata[5]}<br>"
                    "Lv5: %{customdata[6]}"
                    "<extra></extra>"
                ),
            )
        )

    if not top3.empty:
        fig.add_trace(
            go.Scatter(
                x=top3["중반 근거"],
                y=top3["종반 근거"],
                mode="markers+text",
                name="핵심 추천 TOP 3",
                text=[f"#{i} {c}" for i, c in enumerate(top3["캐릭터"], start=1)],
                textposition="top center",
                textfont=dict(size=11, color="#0F172A"),
                marker=dict(
                    symbol="star",
                    size=17,
                    color="#F59E0B",
                    line=dict(width=1.4, color="#78350F"),
                ),
                customdata=top3[hover_cols].to_numpy(),
                hovertemplate=(
                    "<b>⭐ %{customdata[0]}</b> · %{customdata[1]}<br>"
                    "추천 점수: %{customdata[4]:.3f} (%{customdata[8]}티어)<br>"
                    "Lv3: %{customdata[5]}<br>"
                    "Lv5: %{customdata[6]}"
                    "<extra></extra>"
                ),
            )
        )

    # ---- 가중 회귀선: 점 크기(= 추천 점수)를 가중치로 반영한 WLS 추세선 ------
    x_vals = scored["중반 근거"].to_numpy(dtype=float)
    y_vals = scored["종반 근거"].to_numpy(dtype=float)
    # 점 크기는 추천 점수에 단조 증가하므로, 추천 점수를 그대로 회귀 가중치로 사용
    w_vals = np.clip(scores - score_min + 1.0, 1e-6, None)
    reg_note = ""
    if len(x_vals) >= 2 and float(np.ptp(x_vals)) > 1e-9 and float(w_vals.sum()) > 0:
        slope, intercept = np.polyfit(x_vals, y_vals, 1, w=np.sqrt(w_vals))
        x_line = np.linspace(float(x_vals.min()), float(x_vals.max()), 120)
        y_line = slope * x_line + intercept

        y_hat = slope * x_vals + intercept
        w_sum = float(w_vals.sum())
        y_wmean = float((w_vals * y_vals).sum() / w_sum)
        ss_res = float((w_vals * (y_vals - y_hat) ** 2).sum())
        ss_tot = float((w_vals * (y_vals - y_wmean) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        reg_note = f"y = {slope:+.2f}x {intercept:+.2f} · R² {r2:.2f}"

        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="추천 점수 가중 회귀선",
                line=dict(color="#7C3AED", width=2.6, dash="dash"),
                hovertemplate=(
                    "추천 점수 가중 회귀선<br>"
                    "중반 근거: %{x:.3f} → 종반 근거: %{y:.3f}"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_annotation(
            x=1.0, y=0.0, xref="paper", yref="paper",
            xanchor="right", yanchor="bottom",
            text=f"<b>추천 점수 가중 회귀</b> {reg_note}",
            showarrow=False,
            font=dict(size=10, color="#5B21B6"),
            bgcolor="rgba(237,233,254,0.92)",
            bordercolor="rgba(124,58,237,0.35)",
            borderwidth=1,
            borderpad=4,
        )

    median_mid = float(scored["중반 근거"].median())
    median_final = float(scored["종반 근거"].median())
    fig.add_vline(x=median_mid, line_dash="dot", line_width=1, line_color="rgba(100,116,139,0.45)")
    fig.add_hline(y=median_final, line_dash="dot", line_width=1, line_color="rgba(100,116,139,0.45)")
    fig.add_annotation(
        x=median_mid, y=1.02, yref="paper", text=f"중반 중앙값 {median_mid:.2f}",
        showarrow=False, font=dict(size=10, color="#64748B"),
    )
    fig.add_annotation(
        x=1.0, y=median_final, xref="paper", text=f"종반 중앙값 {median_final:.2f}",
        showarrow=False, xanchor="right", yanchor="bottom",
        font=dict(size=10, color="#64748B"),
    )

    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="중반 근거 (위치선정)", gridcolor="rgba(15,23,42,0.06)", zeroline=False),
        yaxis=dict(title="종반 근거 (종반 스퍼트)", gridcolor="rgba(15,23,42,0.06)", zeroline=False),
        hovermode="closest",
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})

    st.divider()

    # ---- 추천 조합 상세 순위 (정렬된 단일 툴바) --------------------------------
    st.markdown("##### 추천 조합 상세 순위")
    t1, t2, t3 = st.columns([2.2, 1.6, 1.0], vertical_alignment="center")
    with t1:
        dedup_best = st.toggle(
            "캐릭터·승부복당 최고 점수 조합만 표시",
            value=_keep("tab1_dedup_best", True),
            key="tab1_dedup_best",
        )
        _remember("tab1_dedup_best", dedup_best)
    with t2:
        top_limit = st.segmented_control(
            "표시 범위",
            options=["Top 10", "Top 20", "전체 추천(S·A)"],
            default=_keep("tab1_top_limit", "Top 10"),
            key="tab1_top_limit",
            label_visibility="collapsed",
            width="stretch",
        )
        top_limit = top_limit or "Top 10"
        _remember("tab1_top_limit", top_limit)

    table_source = distinct_best if dedup_best else scored
    if top_limit == "Top 10":
        shown = table_source.head(10).copy()
    elif top_limit == "Top 20":
        shown = table_source.head(20).copy()
    else:
        shown = table_source[table_source["티어"].isin(["S", "A"])].copy()

    shown.insert(0, "순위", range(1, len(shown) + 1))
    display = shown[
        ["순위", "티어", "캐릭터", "승부복", "Lv3 선택", "Lv5 선택",
         "조합 분류", "작전 태그", "최종 점수", "중반 근거", "종반 근거", "고유기"]
    ].rename(columns={"최종 점수": "추천 점수"})

    with t3:
        st.download_button(
            "⬇️ CSV 저장",
            data=display.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"recommended_combos_{int(course['코스ID'])}_{selected_style}.csv",
            mime="text/csv",
            width="stretch",
        )

    st.caption(
        f"표시: **{len(display):,}개 조합** · "
        f"티어 기준 S ≥ {thresholds['q90']:.2f} · A ≥ {thresholds['q75']:.2f} · B ≥ {thresholds['q50']:.2f}"
    )

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "순위": st.column_config.NumberColumn("순위", format="%d", width="small"),
            "티어": st.column_config.TextColumn("티어", width="small"),
            "캐릭터": st.column_config.TextColumn("캐릭터", width="medium"),
            "승부복": st.column_config.TextColumn("승부복", width="medium"),
            "Lv3 선택": st.column_config.TextColumn("Lv3 선택", width="medium"),
            "Lv5 선택": st.column_config.TextColumn("Lv5 선택", width="medium"),
            "조합 분류": st.column_config.TextColumn("조합 분류", width="small"),
            "작전 태그": st.column_config.TextColumn("작전 태그", width="small"),
            "추천 점수": st.column_config.NumberColumn("추천 점수", format="%.2f"),
            "중반 근거": st.column_config.NumberColumn("중반 근거", format="%.2f"),
            "종반 근거": st.column_config.NumberColumn("종반 근거", format="%.2f"),
            "고유기": st.column_config.TextColumn("고유기", width="medium"),
        },
    )


# -----------------------------------------------------------------------------
# 11. Tab 2: 지형 프로파일 및 종반 진입점
# -----------------------------------------------------------------------------
def render_tab2(course: pd.Series, sections_all: pd.DataFrame) -> None:
    st.subheader("📐 선택 코스 지형 프로파일 및 종반 진입점 분석")

    course_id = int(course["코스ID"])
    distance = int(course["거리(m)"])
    final_start = distance * 2 / 3
    raw_db_final_start = course.get("종반 시작(m)", np.nan)
    db_final_start = float(raw_db_final_start) if pd.notna(raw_db_final_start) else float(final_start)

    st.caption(
        f"{course['경기장']} · {course['노면']} · {distance:,}m · {course['거리구분']} · "
        f"코너 {int(course['코너 수'])}개 / 직선 {int(course['직선 수'])}개"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("코스ID", f"{course_id}")
    m2.metric("코스 거리", f"{distance:,}m")
    m3.metric("종반 시작 (2/3)", f"{final_start:,.0f}m")
    m4.metric("코스DB 종반 시작", f"{db_final_start:,.0f}m")
    st.caption(f"코스DB 값과 2/3 계산값의 차이: {db_final_start - final_start:+.2f}m")

    # ---- GameTora 세부 경기장 전경 & 한국어 코스 다이어그램 실시간 연동 ---------
    gt = get_gametora_racetrack_assets(course_id)
    st.divider()
    gh1, gh2 = st.columns([2.1, 1.3], vertical_alignment="center")
    with gh1:
        st.markdown("##### 🏟️ GameTora 세부 경기장 전경 & 공식 코스 다이어그램")
        st.caption(
            f"선택한 **{gt['track_ko']} 경기장 ({course['노면']} {distance:,}m · 코스ID {course_id})** 의 "
            "GameTora 한국어 트랙·고저차·스퍼트 시작점 다이어그램입니다."
        )
    with gh2:
        gt_mode = st.segmented_control(
            "다이어그램 모드",
            options=["간략 보기", "범례 전체도"],
            default=_keep("gt_diagram_mode", "간략 보기"),
            key="gt_diagram_mode",
            label_visibility="collapsed",
            width="stretch",
        )
        gt_mode = gt_mode or "간략 보기"
        _remember("gt_diagram_mode", gt_mode)

    diagram_url = gt["full_url"] if gt_mode == "범례 전체도" else gt["simple_url"]

    gc1, gc2 = st.columns([1.0, 2.7], vertical_alignment="center")
    with gc1:
        st.markdown(
            f"""
            <div class="gt-venue-card">
              <img src="{_escape_html(gt['icon_url'])}"
                   alt="{_escape_html(gt['track_ko'])}"
                   loading="lazy" decoding="async"
                   referrerpolicy="no-referrer" />
              <div class="gt-venue-title">{_escape_html(gt['track_ko'])} 레이스장</div>
              <div class="gt-venue-sub">
                {_escape_html(course['노면'])} · {distance:,}m ({_escape_html(course['거리구분'])})<br>
                코너 {int(course['코너 수'])}개 · 직선 {int(course['직선 수'])}개
              </div>
              <div>
                <a class="gt-link-btn" href="{_escape_html(gt['page_url'])}" target="_blank" rel="noopener noreferrer">
                  🔗 GameTora 경기장 상세
                </a>
                <a class="gt-link-btn" href="{_escape_html(gt['full_url'])}" target="_blank" rel="noopener noreferrer">
                  🔍 원본 이미지
                </a>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with gc2:
        st.markdown(
            f"""
            <div class="gt-diagram-card">
              <img src="{_escape_html(diagram_url)}"
                   alt="{_escape_html(gt['track_ko'])} {distance}m 코스 다이어그램"
                   loading="lazy" decoding="async"
                   referrerpolicy="no-referrer" />
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    sections = sections_all[sections_all["코스ID"] == course_id].copy()
    if sections.empty:
        st.warning("선택한 코스ID의 코스구간 데이터가 없습니다. 다른 코스를 선택해 주세요.")
        return

    sections["구간 종류"] = sections["구간 종류"].replace({"": "기타"}).fillna("기타")

    bh1, bh2 = st.columns([2.0, 1.4], vertical_alignment="center")
    with bh1:
        st.markdown("##### 📊 구간 비중별 원그래프")
        st.caption(
            f"전체 코스 거리(**{distance:,}m**) 대비 **직선 · 코너 · 오르막 · 내리막** 구간의 비중과 "
            "초반·중반·종반 구성을 원그래프로 표시합니다."
        )
    with bh2:
        share_mode = st.segmented_control(
            "비중 기준",
            options=["코스 대비 비중", "구간 내 구성비"],
            default=_keep("sec_share_mode", "코스 대비 비중"),
            key="sec_share_mode",
            label_visibility="collapsed",
            width="stretch",
        )
        share_mode = share_mode or "코스 대비 비중"
        _remember("sec_share_mode", share_mode)

    # 직선 / 코너 / 오르막 / 내리막 4대 구간 고정 집계 (0m 구간도 명시해 지형 유무를 한눈에 파악)
    base_types = ["직선", "코너", "오르막", "내리막"]
    extra_types = [t for t in sections["구간 종류"].unique() if t not in base_types]
    ordered_types = base_types + sorted(extra_types)

    agg_rows: list[dict[str, object]] = []
    denom_course = max(float(distance), 1.0)
    for stype in ordered_types:
        sub = sections[sections["구간 종류"] == stype]
        total_m = float(sub["길이(m)"].sum()) if not sub.empty else 0.0
        early_m = float(sub["초반(m)"].sum()) if not sub.empty else 0.0
        mid_m = float(sub["중반(m)"].sum()) if not sub.empty else 0.0
        final_m = float(sub["종반(m)"].sum()) if not sub.empty else 0.0
        cnt = int(len(sub))

        # 구간별 초+중+종 합계가 길이(m)와 미세하게 다를 경우 비례 보정
        phase_sum = early_m + mid_m + final_m
        if total_m > 0 and phase_sum <= 0:
            early_m, mid_m, final_m = 0.0, total_m, 0.0
            phase_sum = total_m

        if share_mode == "구간 내 구성비":
            d = phase_sum if phase_sum > 0 else 1.0
            e_pct = early_m / d * 100.0 if total_m > 0 else 0.0
            m_pct = mid_m / d * 100.0 if total_m > 0 else 0.0
            f_pct = final_m / d * 100.0 if total_m > 0 else 0.0
            tot_pct = (e_pct + m_pct + f_pct) if total_m > 0 else 0.0
        else:
            e_pct = early_m / denom_course * 100.0
            m_pct = mid_m / denom_course * 100.0
            f_pct = final_m / denom_course * 100.0
            tot_pct = total_m / denom_course * 100.0

        agg_rows.append({
            "구간 종류": stype,
            "구간 수": cnt,
            "총 길이(m)": total_m,
            "총 비중(%)": tot_pct,
            "초반(m)": early_m,
            "중반(m)": mid_m,
            "종반(m)": final_m,
            "초반": e_pct,
            "중반": m_pct,
            "종반": f_pct,
            "라벨": f"{tot_pct:.1f}% ({total_m:,.0f}m · {cnt}회)" if total_m > 0 else "0.0% (없음)",
        })

    # 4개 구간별 도넛(원그래프): 조각=초/중/종 구성비, 중앙=코스 대비 비중
    st.caption(
        "도넛 조각은 초반·중반·종반 구성비, 중앙은 코스 대비 구간 비중입니다. "
        "‘코스 대비 비중’ 모드의 회색 조각은 코스의 나머지 구간입니다."
    )
    donut_cols = st.columns(4)
    for idx, row in enumerate(agg_rows):
        stype = str(row["구간 종류"])
        total_m = float(row["총 길이(m)"])
        tot_pct = float(row["총 비중(%)"])
        cnt = int(row["구간 수"])
        e_pct = float(row["초반"])
        m_pct = float(row["중반"])
        f_pct = float(row["종반"])

        if total_m <= 0:
            values = [100.0]
            labels = ["없음"]
            colors = ["#E2E8F0"]
            center = "0.0%"
            hover = f"<b>{_escape_html(stype)}</b><br>해당 구간 없음<extra></extra>"
        elif share_mode == "구간 내 구성비":
            values = [e_pct, m_pct, f_pct]
            labels = list(PHASES)
            colors = [PHASE_COLORS[p] for p in PHASES]
            center = "100%"
            hover = (
                f"<b>{_escape_html(stype)} · %{{label}}</b><br>"
                f"구간 내 비중: %{{value:.1f}}%<br>"
                f"구간 총합: {total_m:,.0f}m ({tot_pct:.1f}% · {cnt}회)<extra></extra>"
            )
        else:
            values = [e_pct, m_pct, f_pct, max(0.0, 100.0 - tot_pct)]
            labels = [*PHASES, "나머지 코스"]
            colors = [PHASE_COLORS[p] for p in PHASES] + ["#E2E8F0"]
            center = f"{tot_pct:.1f}%"
            hover = (
                f"<b>{_escape_html(stype)} · %{{label}}</b><br>"
                f"코스 대비 비중: %{{value:.1f}}%<br>"
                f"구간 총합: {total_m:,.0f}m ({tot_pct:.1f}% · {cnt}회)<extra></extra>"
            )

        donut = go.Figure(
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=1)),
                textinfo="none",
                hovertemplate=hover,
                showlegend=False,
            )
        )
        donut.update_layout(
            height=215,
            margin=dict(l=4, r=4, t=6, b=6),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            hoverlabel=dict(bgcolor="white", font_size=12),
            annotations=[
                dict(
                    text=f"<b>{center}</b>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=17, color="#0F172A"),
                )
            ],
        )
        with donut_cols[idx % 4]:
            st.markdown(f"**{_escape_html(stype)}**")
            st.plotly_chart(
                donut,
                width="stretch",
                config={"displayModeBar": False, "responsive": True},
                key=f"section_donut_{idx}_{stype}",
            )
            st.caption(f"{total_m:,.0f}m · {cnt}회")


    st.caption(
        "직선과 코너 비중의 합은 100%이며, 오르막·내리막은 직선/코너 구간 위에 중첩되어 계산됩니다."
    )

    with st.expander("구간 상세 데이터 보기"):
        detail = sections[
            ["구간 종류", "구간 번호", "시작(m)", "끝(m)", "길이(m)", "초반(m)", "중반(m)", "종반(m)"]
        ].copy()
        st.dataframe(
            detail,
            hide_index=True,
            width="stretch",
            column_config={
                "시작(m)": st.column_config.NumberColumn("시작(m)", format="%.0f"),
                "끝(m)": st.column_config.NumberColumn("끝(m)", format="%.0f"),
                "길이(m)": st.column_config.NumberColumn("길이(m)", format="%.0f"),
                "초반(m)": st.column_config.NumberColumn("초반(m)", format="%.1f"),
                "중반(m)": st.column_config.NumberColumn("중반(m)", format="%.1f"),
                "종반(m)": st.column_config.NumberColumn("종반(m)", format="%.1f"),
            },
        )

    with st.expander("코스DB 코너/직선 초·중·종반 비율 보기"):
        ratio_rows = []
        for label, prefix in [("코너", "코너"), ("직선", "직선")]:
            values = [course.get(f"{prefix} {phase}_pct", np.nan) for phase in PHASES]
            if any(pd.notna(v) for v in values):
                ratio_rows.append({
                    "구간": label,
                    "초반(%)": values[0],
                    "중반(%)": values[1],
                    "종반(%)": values[2],
                })
        if ratio_rows:
            st.dataframe(
                pd.DataFrame(ratio_rows),
                hide_index=True,
                width="stretch",
                column_config={
                    "초반(%)": st.column_config.ProgressColumn("초반(%)", format="%.1f%%", min_value=0, max_value=100),
                    "중반(%)": st.column_config.ProgressColumn("중반(%)", format="%.1f%%", min_value=0, max_value=100),
                    "종반(%)": st.column_config.ProgressColumn("종반(%)", format="%.1f%%", min_value=0, max_value=100),
                },
            )
        else:
            st.info("이 코스의 코너/직선 비율 데이터가 비어 있습니다.")


# -----------------------------------------------------------------------------
# 12. Tab 3: 코스·각질·마장 맞춤 스킬 추천 (공용 레어 / 공용 일반 / 고유·진화 완전 분리)
# -----------------------------------------------------------------------------
def _toggle_deck_skill(norm_key: str) -> None:
    deck: list[str] = list(st.session_state.get("skill_deck") or [])
    if norm_key in deck:
        deck = [k for k in deck if k != norm_key]
    else:
        deck.append(norm_key)
    st.session_state["skill_deck"] = deck


def _clear_deck() -> None:
    st.session_state["skill_deck"] = []


def _set_deck_skills(norm_keys: list[str]) -> None:
    seen: list[str] = []
    for k in norm_keys:
        if k and k not in seen:
            seen.append(k)
    st.session_state["skill_deck"] = seen


def _add_deck_skills(norm_keys: list[str]) -> None:
    deck: list[str] = list(st.session_state.get("skill_deck") or [])
    for k in norm_keys:
        if k and k not in deck:
            deck.append(k)
    st.session_state["skill_deck"] = deck


def _sync_deck_from_picker(valid_keys: set[str]) -> None:
    picked = list(st.session_state.get("deck_picker") or [])
    # 다른 코스에서 담았던 비활성 키는 유지하되, 현재 코스 풀의 선택 변경을 반영
    existing = list(st.session_state.get("skill_deck") or [])
    outside = [k for k in existing if k not in valid_keys]
    st.session_state["skill_deck"] = picked + outside


def _render_common_interactive_list(view_df: pd.DataFrame, list_key: str) -> None:
    """
    공용 스킬(레어 / 일반) 추천 리스트:
    - 10_카드시트에 서포트카드가 등록된 스킬 위에 포인터를 올리면 '🃏 획득 가능한 카드 보기' 배지가 나타나고
      클릭 시 해당 스킬의 서포트카드 이미지 갤러리 모달이 열린다.
    - 우측 '+ 담기 / ✓ 담김' 버튼으로 스킬 덱 시뮬레이터에 바로 담을 수 있다.
    """
    current_deck = set(st.session_state.get("skill_deck") or [])
    if current_deck:
        st.markdown(
            f'<div class="deck-banner">🧪 현재 덱 바구니에 <b>{len(current_deck)}개</b> 스킬이 담겨 있습니다. '
            '상단 <b>[🧪 스킬 덱 & 예상 승률]</b> 탭에서 예상 승률과 최적 6장 추천 편성 카드를 확인하세요.</div>',
            unsafe_allow_html=True,
        )

    has_any_cards = bool((view_df["카드수"] > 0).any())
    if has_any_cards:
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2.4, 1.1, 1.3], vertical_alignment="center")
    else:
        c_ctrl1, c_ctrl3 = st.columns([3.5, 1.3], vertical_alignment="center")
        c_ctrl2 = None

    with c_ctrl1:
        query = st.text_input(
            "스킬·태그 검색",
            value=_keep(f"search_{list_key}", ""),
            placeholder="🔍 스킬명 · 태그 · 근거 검색 (예: 코너, 더트, 선행)",
            key=f"search_{list_key}",
            label_visibility="collapsed",
        )
        _remember(f"search_{list_key}", query)

    only_cards = False
    if c_ctrl2 is not None:
        with c_ctrl2:
            only_cards = st.toggle(
                "카드 등록 스킬만",
                value=_keep(f"only_cards_{list_key}", False),
                key=f"only_cards_{list_key}",
            )
            _remember(f"only_cards_{list_key}", only_cards)

    with c_ctrl3:
        page_opt = st.segmented_control(
            "표시 개수",
            options=["15개", "30개", "60개", "전체"],
            default=_keep(f"page_{list_key}", "15개"),
            key=f"page_{list_key}",
            label_visibility="collapsed",
            width="stretch",
        )
        page_opt = page_opt or "15개"
        _remember(f"page_{list_key}", page_opt)

    filtered = view_df.copy()
    if only_cards:
        filtered = filtered[filtered["카드수"] > 0]
    if query and query.strip():
        q = query.strip().lower()
        mask = (
            filtered["스킬명"].str.lower().str.contains(q, regex=False)
            | filtered["적용 태그"].str.lower().str.contains(q, regex=False)
            | filtered["추천 근거"].str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]

    if filtered.empty:
        st.info("검색/필터 조건에 맞는 스킬이 없습니다.")
        return

    filtered = filtered.sort_values(["_tier_rank", "추천 점수"], ascending=[True, False]).reset_index(drop=True)
    limit = len(filtered) if page_opt == "전체" else int(page_opt.replace("개", ""))
    shown = filtered.head(limit)

    if has_any_cards:
        st.caption(
            f"총 **{len(filtered):,}개** 중 상위 **{len(shown):,}개** 표시 (필수 → 추천 → 있으면 좋음 → 비추 순) · "
            "카드가 등록된 스킬에 마우스를 올리면 **🃏 획득 가능한 카드 보기** 가 표시되며 클릭 시 카드 이미지를 볼 수 있습니다."
        )
    else:
        st.caption(
            f"총 **{len(filtered):,}개** 중 상위 **{len(shown):,}개** 표시 (필수 → 추천 → 있으면 좋음 → 비추 순)"
        )

    # 4열 레이아웃: 등급 / 스킬명 / 상세(태그·발동구간·근거) / 덱 담기
    # → 행당 Streamlit 요소 수를 6개 → 4개로 줄여 담기 클릭 시 재렌더링이 빨라집니다.
    h0, h1, h2, h3 = st.columns([0.9, 2.2, 5.0, 1.0])
    h0.markdown('<div class="skill-list-head">추천 등급</div>', unsafe_allow_html=True)
    h1.markdown('<div class="skill-list-head">스킬명</div>', unsafe_allow_html=True)
    h2.markdown(
        '<div class="skill-detail-grid skill-list-head">'
        '<div>각질·마장 / 계열</div><div>발동 구간</div><div>추천 근거</div></div>',
        unsafe_allow_html=True,
    )
    h3.markdown('<div class="skill-list-head">덱 담기</div>', unsafe_allow_html=True)

    for idx, row in shown.iterrows():
        c0, c1, c2, c3 = st.columns([0.9, 2.2, 5.0, 1.0], vertical_alignment="center")
        skill_name = str(row["스킬명"])
        norm_key = str(row["_norm"])
        tier_badge = str(row["등급 배지"])
        tag_label = str(row["적용 태그"])
        reason = str(row["추천 근거"])
        cards = row["cards"] if isinstance(row["cards"], list) else []
        card_cnt = len(cards)
        early, mid, final = float(row["초반"]), float(row["중반"]), float(row["종반"])
        in_deck = norm_key in current_deck

        with c0:
            st.markdown(
                f'<div class="skill-meta-row" style="font-weight:800;">{_escape_html(tier_badge)}</div>',
                unsafe_allow_html=True,
            )

        with c1:
            if card_cnt > 0:
                if st.button(
                    skill_name,
                    key=f"card_btn_{list_key}_{idx}_{norm_key}",
                    width="stretch",
                ):
                    show_support_cards_dialog(skill_name, cards, tier_badge, tag_label, reason)
            else:
                st.markdown(
                    f"""
                    <div class="skill-static-box">
                      <span>{_escape_html(skill_name)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with c2:
            # 패시브·능력치 스킬은 발동 구간이 없으므로 '출발 시 (패시브)'로 표기
            is_passive = "패시브" in str(row["효과"])
            if is_passive:
                phase_block = (
                    '<div class="skill-passive-lbl">🏁 출발 시 '
                    '<span class="skill-passive-tag">(패시브)</span></div>'
                )
            else:
                total_p = max(early + mid + final, 1.0)
                pe, pm, pf = early / total_p * 100, mid / total_p * 100, final / total_p * 100
                phase_block = (
                    '<div class="phase-mini-bar">'
                    f'<div style="width:{pe:.1f}%;background:{PHASE_COLORS["초반"]};"></div>'
                    f'<div style="width:{pm:.1f}%;background:{PHASE_COLORS["중반"]};"></div>'
                    f'<div style="width:{pf:.1f}%;background:{PHASE_COLORS["종반"]};"></div>'
                    '</div>'
                    f'<div class="phase-mini-lbl">초 {early:.0f}% · 중 {mid:.0f}% · 종 {final:.0f}%</div>'
                )
            st.markdown(
                f"""
                <div class="skill-detail-grid">
                  <div class="skill-meta-row">
                    <span class="skill-tag-pill">{_escape_html(tag_label)}</span>
                    <span>{_escape_html(row['효과'])}</span>
                  </div>
                  <div>
                    {phase_block}
                  </div>
                  <div class="skill-meta-row">{_escape_html(reason)}</div>
                </div>
                <div class="skill-row-sep"></div>
                """,
                unsafe_allow_html=True,
            )

        with c3:
            st.button(
                "✓ 담김" if in_deck else "+ 담기",
                key=f"deck_add_{list_key}_{idx}_{norm_key}",
                type="primary" if in_deck else "secondary",
                on_click=_toggle_deck_skill,
                args=(norm_key,),
                width="stretch",
            )


def _render_skill_category_view(
    scored_skills: pd.DataFrame,
    is_unique_mode: bool,
    cat_title: str,
    course: pd.Series,
    selected_style: str,
    category_key: str,
) -> None:
    if scored_skills.empty:
        st.info(f"해당 조건에 맞는 {cat_title} 데이터가 없습니다.")
        return

    distance_class = str(course["거리구분"])
    counts = {tier: int((scored_skills["추천 등급"] == tier).sum()) for tier in SKILL_TIERS}
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🔴 필수", f"{counts['필수']}개")
    k2.metric("🔵 추천", f"{counts['추천']}개")
    k3.metric("🟢 있으면 좋음", f"{counts['있으면 좋음']}개")
    k4.metric("⚪ 비추", f"{counts['비추']}개")

    if is_unique_mode:
        f_col1, f_col2 = st.columns([2.2, 1.0], vertical_alignment="center")
    else:
        f_col1 = st.container()
        f_col2 = None

    with f_col1:
        tier_filter = st.pills(
            "추천 등급 보기",
            options=["전체 (필수→비추 순)"] + SKILL_TIERS,
            default=_keep(f"tier_filter_{category_key}", "전체 (필수→비추 순)"),
            selection_mode="single",
            key=f"tier_filter_{category_key}",
            label_visibility="collapsed",
        )
        tier_filter = tier_filter or "전체 (필수→비추 순)"
        _remember(f"tier_filter_{category_key}", tier_filter)

    view_df = scored_skills.copy()
    if tier_filter in SKILL_TIERS:
        view_df = view_df[view_df["추천 등급"] == tier_filter]

    if is_unique_mode and f_col2 is not None:
        with f_col2:
            char_options = ["전체 캐릭터"] + sorted(
                c for c in scored_skills["캐릭터"].dropna().unique() if str(c).strip()
            )
            kept_char = _keep(f"char_filter_{category_key}", "전체 캐릭터")
            char_index = char_options.index(kept_char) if kept_char in char_options else 0
            chosen_char = st.selectbox(
                "캐릭터 필터",
                char_options,
                index=char_index,
                key=f"char_filter_{category_key}",
                label_visibility="collapsed",
            )
            _remember(f"char_filter_{category_key}", chosen_char)
            if chosen_char != "전체 캐릭터":
                view_df = view_df[view_df["캐릭터"] == chosen_char]

    if view_df.empty:
        st.info("선택한 등급/캐릭터 조건에 해당하는 스킬이 없습니다.")
        return

    view_df = view_df.sort_values(["_tier_rank", "추천 점수"], ascending=[True, False]).reset_index(drop=True)

    st.divider()

    # ---- 각질·거리 집중 구간 가중 합산 상위 10 (발동 구간 분포 위) -------------
    emphasis_weights = combine_phase_weights(selected_style, distance_class)
    # 패시브·능력치 스킬은 발동 구간 비중이 의미가 없으므로 랭킹에서도 제외한다.
    active_pool = view_df[~view_df["효과"].astype(str).str.contains("패시브")].reset_index(drop=True)
    ranked = rank_dataframe(active_pool, emphasis_weights, top_n=10)

    weight_caption = " · ".join(
        f"{phase} {emphasis_weights[phase] * 100:.1f}%" for phase in PHASES
    )
    st.markdown(
        f"##### 🎯 {selected_style} · {distance_class} 집중 구간 합산 상위 10"
    )
    st.caption(
        f"각질 가중치 + 거리 가중치 합산: **{weight_caption}** · "
        "스킬의 초/중/종반 발동 비중에 가중치를 곱해 합산한 값(최대 가중치=100%) 기준입니다."
    )

    if ranked.empty:
        st.info("표시할 액티브 스킬이 없습니다.")
    else:
        table_rows = []
        for rank_no, (_, r) in enumerate(ranked.iterrows(), start=1):
            score = float(r["_emphasis_score"])
            phase_cells = []
            for phase in PHASES:
                value = max(0.0, min(100.0, float(r[phase])))
                phase_cells.append(
                    f'<td class="phase-cell">'
                    f'<div class="phase-cell-top">{value:.0f}%</div>'
                    f'<div class="phase-cell-track">'
                    f'<div style="width:{value:.1f}%;background:{PHASE_COLORS[phase]};"></div>'
                    "</div></td>"
                )
            table_rows.append(
                "<tr>"
                f'<td class="rank-no">{rank_no}</td>'
                f'<td class="rank-name">{_escape_html(str(r["스킬명"]))}</td>'
                f'<td class="rank-score">{score:.1f}%</td>'
                f"{''.join(phase_cells)}"
                "</tr>"
            )
        st.markdown(
            '<div class="phase-rank-table-wrap">'
            '<table class="phase-rank-table">'
            "<thead><tr>"
            '<th class="rank-no">순위</th>'
            '<th class="rank-name">스킬명</th>'
            '<th class="rank-score">집중 구간 합산 비중</th>'
            "<th>초반</th><th>중반</th><th>종반</th>"
            "</tr></thead><tbody>"
            + "".join(table_rows)
            + "</tbody></table></div>",
            unsafe_allow_html=True,
        )

        chart_names = [str(x) for x in ranked["스킬명"].tolist()]
        chart_scores = [float(x) for x in ranked["_emphasis_score"].tolist()]
        chart_custom = [
            (float(e), float(m), float(f))
            for e, m, f in zip(
                ranked["초반"].tolist(),
                ranked["중반"].tolist(),
                ranked["종반"].tolist(),
            )
        ]
        rank_fig = go.Figure(
            go.Bar(
                x=chart_names,
                y=chart_scores,
                marker=dict(color="#2563EB", line=dict(width=0)),
                customdata=chart_custom,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "집중 구간 합산: %{y:.1f}%<br>"
                    "초반 %{customdata[0]:.1f}% · 중반 %{customdata[1]:.1f}% · 종반 %{customdata[2]:.1f}%"
                    "<extra></extra>"
                ),
                text=[f"{v:.0f}%" for v in chart_scores],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10, color="#334155"),
            )
        )
        rank_fig.update_layout(
            height=380,
            margin=dict(l=10, r=16, t=24, b=95),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            yaxis=dict(
                title="집중 구간 합산 비중 (%)",
                range=[0, 100],
                ticksuffix="%",
                gridcolor="rgba(15,23,42,0.06)",
                zeroline=False,
            ),
            xaxis=dict(
                title="",
                tickangle=-32,
                tickfont=dict(size=11),
                automargin=True,
            ),
            hoverlabel=dict(bgcolor="white", font_size=12),
            showlegend=False,
        )
        st.plotly_chart(rank_fig, width="stretch", config={"displayModeBar": False, "responsive": True})

    # ---- Chart 3: 추천 순위 상위 스킬 위상 비중 누적 막대 --------------------
    chart_pool = active_pool
    chart_top_n = min(18, len(chart_pool))

    if chart_top_n == 0:
        st.info("패시브·능력치 스킬은 발동 구간이 없어 분포 그래프에서 제외됩니다. (표시할 액티브 스킬이 없습니다)")
    else:
        chart_df = chart_pool.head(chart_top_n).iloc[::-1].copy()
        if is_unique_mode:
            chart_df["y_label"] = (
                "[" + chart_df["추천 등급"] + "] "
                + chart_df["스킬명"] + " (" + chart_df["캐릭터"] + ")"
            )
            chart_df["card_hint"] = ""
        else:
            chart_df["y_label"] = "[" + chart_df["추천 등급"] + "] " + chart_df["스킬명"]
            chart_df["card_hint"] = chart_df["카드수"].apply(
                lambda n: f"<br>🃏 획득 가능한 카드 보기 ({int(n)}장 · 하단 스킬 클릭)" if int(n) > 0 else ""
            )

        st.markdown(
            f"##### {course['노면']} · {distance_class} · {selected_style} "
            f"{cat_title} 추천 상위 {chart_top_n}개 발동 구간 분포"
        )
        st.caption(
            "코스·마장·작전 자동 가중치 추천 순(필수 → 추천 → 있으면 좋음 → 비추)으로 정렬되어 있습니다. "
            "패시브·능력치 스킬은 발동 구간이 없어 그래프에서 제외했습니다."
        )

        fig = go.Figure()
        for phase in PHASES:
            fig.add_trace(
                go.Bar(
                    y=chart_df["y_label"],
                    x=chart_df[phase],
                    name=phase,
                    orientation="h",
                    marker=dict(color=PHASE_COLORS[phase], line=dict(width=0)),
                    customdata=list(zip(
                        chart_df["추천 등급"].tolist(),
                        chart_df["추천 점수"].tolist(),
                        chart_df["추천 근거"].tolist(),
                        chart_df["card_hint"].tolist(),
                    )),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        f"{phase} 비중: %{{x:.1f}}%<br>"
                        "등급: %{customdata[0]} (추천 점수 %{customdata[1]:.1f})<br>"
                        "근거: %{customdata[2]}%{customdata[3]}"
                        "<extra></extra>"
                    ),
                )
            )

        fig.add_vline(x=50, line_dash="dot", line_width=1, line_color="rgba(100,116,139,0.45)")
        height = min(780, max(340, 30 * len(chart_df) + 130))
        fig.update_layout(
            barmode="stack",
            height=height,
            margin=dict(l=10, r=20, t=34, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis=dict(
                title="발동 비중 (%)",
                range=[0, 100],
                ticksuffix="%",
                gridcolor="rgba(15,23,42,0.06)",
                zeroline=False,
            ),
            yaxis=dict(
                title="",
                tickfont=dict(size=11),
                automargin=True,
            ),
            hoverlabel=dict(bgcolor="white", font_size=12),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True})

    st.divider()

    st.markdown(f"##### {cat_title} 추천 리스트")

    if not is_unique_mode:
        _render_common_interactive_list(view_df, list_key=category_key)
    else:
        display_df = view_df[
            ["등급 배지", "캐릭터", "스킬명", "종류", "추천 근거", "초반", "중반", "종반", "조건"]
        ].rename(columns={
            "등급 배지": "추천 등급",
            "종류": "스킬 구분",
            "조건": "조건식",
        })
        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch",
            column_config={
                "추천 등급": st.column_config.TextColumn("추천 등급", width="small"),
                "캐릭터": st.column_config.TextColumn("캐릭터", width="medium"),
                "스킬명": st.column_config.TextColumn("스킬명", width="medium"),
                "스킬 구분": st.column_config.TextColumn("스킬 구분", width="small"),
                "추천 근거": st.column_config.TextColumn("추천 근거", width="medium"),
                "초반": st.column_config.ProgressColumn("초반", format="%.1f%%", min_value=0, max_value=100),
                "중반": st.column_config.ProgressColumn("중반", format="%.1f%%", min_value=0, max_value=100),
                "종반": st.column_config.ProgressColumn("종반", format="%.1f%%", min_value=0, max_value=100),
                "조건식": st.column_config.TextColumn("조건식", width="large"),
            },
        )


def render_tab3(
    rare_scored: pd.DataFrame,
    normal_scored: pd.DataFrame,
    unique_scored: pd.DataFrame,
    course: pd.Series,
    mode: str,
    selected_style: str,
) -> None:
    st.subheader("⚡ 코스 · 각질 · 마장 맞춤 스킬 추천 시스템")

    distance_class = str(course["거리구분"])
    distance = int(course["거리(m)"])
    st.caption(
        f"**{course['경기장']} {course['노면']} {distance:,}m ({distance_class})** · "
        f"작전 **{selected_style}** · {MODE_SHORT.get(mode, mode)} 기준으로 "
        "공용 스킬(**레어 / 일반 분리**)과 **캐릭터 고유·진화**를 각각 "
        "**필수 → 추천 → 있으면 좋음 → 비추** 순으로 추천합니다."
    )

    cat_labels = {
        "common_rare": f"🌟 공용 · 레어 ({len(rare_scored):,})",
        "common_normal": f"📘 공용 · 일반 · 카드 연동 ({len(normal_scored):,})",
        "unique": f"✨ 캐릭터 고유·진화 ({len(unique_scored):,})",
    }

    selected_cat = st.segmented_control(
        "스킬 분류",
        options=["common_rare", "common_normal", "unique"],
        default=_keep("skill_category_switch", "common_normal"),
        format_func=lambda k: cat_labels[k],
        selection_mode="single",
        key="skill_category_switch",
        label_visibility="collapsed",
        width="stretch",
    )
    selected_cat = selected_cat or "common_normal"
    _remember("skill_category_switch", selected_cat)

    if selected_cat == "common_rare":
        _render_skill_category_view(
            rare_scored,
            is_unique_mode=False,
            cat_title="공용 레어 스킬",
            course=course,
            selected_style=selected_style,
            category_key="common_rare",
        )
    elif selected_cat == "common_normal":
        _render_skill_category_view(
            normal_scored,
            is_unique_mode=False,
            cat_title="공용 일반 스킬",
            course=course,
            selected_style=selected_style,
            category_key="common_normal",
        )
    else:
        _render_skill_category_view(
            unique_scored,
            is_unique_mode=True,
            cat_title="캐릭터 고유·진화 스킬",
            course=course,
            selected_style=selected_style,
            category_key="unique",
        )


# -----------------------------------------------------------------------------
# 13. Tab 4: 스킬 덱 바구니 & 예상 승률 · 추천 편성 카드 시뮬레이터
# -----------------------------------------------------------------------------
def simulate_deck_win_rate(
    deck_rows: pd.DataFrame,
    target_char_row: pd.Series | None,
    profile: dict[str, object],
    mode: str,
    selected_style: str,
) -> dict[str, object]:
    """
    담긴 스킬들의 추천 등급·위상 커버리지·가속/속도/회복 밸런스·불발 패널티와
    선택한 육성 목표 캐릭터의 기본 경쟁력을 결합해 예상 우승률(1위)과 입상률(1~3위)을 추정한다.
    """
    dist_class = str(profile["dist_class"])

    # 목표 캐릭터 기본 역량 보정 (0 ~ +12점)
    char_power = 0.0
    if target_char_row is not None:
        pct = float(target_char_row.get("점수 백분위", 0.5))
        char_power = 4.0 + pct * 8.0

    if deck_rows.empty:
        base_win = round(10.0 + char_power * 0.45, 1)
        base_top3 = round(min(95.0, base_win * 2.55), 1)
        return {
            "win_prob": base_win,
            "top3_prob": base_top3,
            "grade": "C",
            "safety": "",
            "phase_cov": {"초반": 0.0, "중반": 0.0, "종반": 0.0},
            "diagnostics": [
                "💡 스킬 바구니가 비어 있습니다. 아래에서 스킬을 담거나 [⚡ 필수 스킬 자동 담기]를 눌러 시뮬레이션을 시작하세요."
            ],
            "invalid_count": 0,
        }

    # 최신 트렌드는 스킬 50개 내외를 기본으로 갖추므로, 담긴 스킬 1개의 순수 기여도를 낮춰 잡는다.
    tier_points = {"필수": 3.4, "추천": 2.1, "있으면 좋음": 1.0, "비추": -1.2}
    raw_skill_power = 0.0
    rare_cnt = 0
    must_cnt = 0
    rec_cnt = 0
    invalid_cnt = 0
    has_final_accel = False
    has_mid_speed = False
    has_recovery = False
    has_early_accel = False

    early_sum = 0.0
    mid_sum = 0.0
    final_sum = 0.0

    for _, r in deck_rows.iterrows():
        tier = str(r["추천 등급"])
        grade = str(r["등급"])
        eff = str(r["효과"])
        early, mid, final = float(r["초반"]), float(r["중반"]), float(r["종반"])
        accel = float(r["가속도"]) if pd.notna(r.get("가속도", np.nan)) else 0.0

        # 코스·환경 조건 일반 스킬은 추천 등급은 그대로 두되 승률 반영만 약하게 조정한다.
        is_env_weak = (
            grade != "레어"
            and tier != "비추"
            and bool(r.get("_env_boosted", False))
        )
        pts = tier_points.get(tier, 2.0)
        if grade == "레어" and tier != "비추":
            pts *= 1.15
            rare_cnt += 1
        if is_env_weak:
            pts *= 0.40
        raw_skill_power += pts

        if tier == "필수":
            must_cnt += 1
        elif tier == "추천":
            rec_cnt += 1
        elif tier == "비추":
            invalid_cnt += 1

        if tier != "비추":
            weight_mult = 1.25 if grade == "레어" else 0.90
            early_sum += (early / 100.0) * weight_mult
            mid_sum += (mid / 100.0) * weight_mult
            final_sum += (final / 100.0) * weight_mult

            if not is_env_weak:
                if ("가속" in eff or accel > 0) and final >= 40.0:
                    has_final_accel = True
                if ("가속" in eff or accel > 0) and early >= 65.0:
                    has_early_accel = True
                if ("속도" in eff or "복합" in eff) and mid >= 45.0:
                    has_mid_speed = True
                if "지구력 회복" in eff:
                    has_recovery = True

    # 시너지 보너스 / 결함 패널티
    synergy = 0.0
    diagnostics: list[str] = []

    if has_final_accel:
        synergy += 6.0 if mode == MODE_CM else 4.0
        diagnostics.append("✅ 종반 핵심 가속 스킬이 포함되어 스퍼트 경쟁력이 확보되었습니다.")
    else:
        synergy -= 4.0 if mode == MODE_CM else 1.5
        diagnostics.append("⚠️ 종반 가속 계열 스킬이 부족합니다. (필수/추천 종반 가속 추가 권장)")

    if has_mid_speed:
        synergy += 5.5 if mode == MODE_LOH else 3.0
        diagnostics.append("✅ 중반 속도·위치선정 스킬이 포함되어 안정적인 전개가 가능합니다.")
    else:
        synergy -= 3.0 if mode == MODE_LOH else 1.5
        diagnostics.append("💡 중반 속도/위치선정 스킬을 1~2개 보강하면 순위 안정성이 올라갑니다.")

    if dist_class == "장거리":
        if has_recovery:
            synergy += 4.5
            diagnostics.append("✅ 장거리용 지구력 회복 스킬이 포함되어 스태미나 리스크를 줄였습니다.")
        else:
            synergy -= 4.0
            diagnostics.append("⚠️ 장거리 코스입니다. 지구력 회복 스킬 1개 이상 편성을 권장합니다.")

    if selected_style == "도주" and has_early_accel:
        synergy += 3.0
        diagnostics.append("✅ 도주 각질에 유효한 초반 가속 스킬 시너지가 적용됩니다.")

    if rare_cnt >= 2:
        synergy += min(rare_cnt * 1.0, 4.0)

    if invalid_cnt > 0:
        diagnostics.append(
            f"⚠️ 현재 코스·작전에 맞지 않는 비추/불발 스킬 **{invalid_cnt}개**가 포함되어 있습니다. 제거하면 효율이 개선됩니다."
        )

    valid_cnt = len(deck_rows) - invalid_cnt
    if valid_cnt < 4:
        diagnostics.append(
            f"💡 유효 스킬이 {valid_cnt}개뿐입니다. 최신 트렌드는 50개 내외 스킬을 기본으로 갖추므로, "
            "12개 이상부터 승률이 크게 상승합니다."
        )

    # 총 전력 점수 → 승률 매핑 (스킬 50개 내외 풀빌드 기준으로 하향 재조정)
    total_power = char_power + raw_skill_power + synergy
    # 12개 → ~36%, 20개 → ~59%, 30개 → ~78%, 50개 → ~91%
    sigmoid = 1.0 / (1.0 + float(np.exp(-(total_power - 62.0) / 30.0)))
    win_prob = 5.0 + 92.0 * sigmoid
    if mode == MODE_LOH:
        # LOH(12인 출주 중 팀 1~3위 안정)는 1위 확률은 다소 보수적, 1~3위 입상률은 높게 반영
        win_prob *= 0.94
        sigmoid3 = 1.0 / (1.0 + float(np.exp(-(total_power - 40.0) / 32.0)))
        top3_prob = min(98.0, max(win_prob + 8.0, 24.0 + 74.0 * sigmoid3))
    else:
        sigmoid3 = 1.0 / (1.0 + float(np.exp(-(total_power - 60.0) / 48.0)))
        top3_prob = min(97.0, max(win_prob + 10.0, 20.0 + 76.0 * sigmoid3))

    win_prob = round(float(np.clip(win_prob, 5.0, 96.0)), 1)
    top3_prob = round(float(np.clip(top3_prob, win_prob + 8.0, 98.5)), 1)

    # ---- 레이스 모드별 안정권 판정 -------------------------------------------
    # LOH: 1위 85% 이상 또는 1~3위 입상률 95% 이상 → 최고등급 안정권
    # CM : 1위 우승률 90% 이상 → 1등 안정권
    if mode == MODE_LOH and (win_prob >= 85.0 or top3_prob >= 95.0):
        safety = "최고등급 안정권"
    elif mode == MODE_CM and win_prob >= 90.0:
        safety = "1등 안정권"
    else:
        safety = ""

    # 덱 완성도 등급: CM은 1위 우승률, LOH는 1위·입상 균형으로 평가
    if mode == MODE_LOH:
        grade_metric = 0.55 * win_prob + 0.45 * top3_prob
    else:
        grade_metric = win_prob
    if grade_metric >= 88.0:
        grade = "S+"
    elif grade_metric >= 70.0:
        grade = "S"
    elif grade_metric >= 50.0:
        grade = "A"
    elif grade_metric >= 30.0:
        grade = "B"
    else:
        grade = "C"

    phase_cov = {
        "초반": round(min(100.0, early_sum / 2.2 * 100.0), 1),
        "중반": round(min(100.0, mid_sum / 3.2 * 100.0), 1),
        "종반": round(min(100.0, final_sum / 3.2 * 100.0), 1),
    }

    return {
        "win_prob": win_prob,
        "top3_prob": top3_prob,
        "grade": grade,
        "safety": safety,
        "phase_cov": phase_cov,
        "diagnostics": diagnostics[:5],
        "invalid_count": invalid_cnt,
        "must_count": must_cnt,
        "rec_count": rec_cnt,
    }


def recommend_support_deck(
    deck_rows: pd.DataFrame,
    normal_scored: pd.DataFrame,
    card_catalog: list[dict[str, object]],
    dist_class: str,
    trainee_char: str | None = None,
    max_cards: int = 6,
    synergy_map: dict[str, tuple[float, str]] | None = None,
) -> dict[str, object]:
    """
    가중치 탐욕 집합 커버(Weighted Greedy Set-Cover)로 바구니에 담은 스킬들을
    가장 많이 커버하면서 거리별 스탯 타입 밸런스·중복 캐릭터 금지를 지키는 최적 6장 서포트카드 편성을 추천한다.
    """
    if not card_catalog:
        return {
            "cards": [],
            "covered_norms": set(),
            "uncovered_card_skills": [],
            "rare_skills": [],
            "coverage_pct": 0.0,
        }

    # 거리구분별 권장 서포트카드 타입 배분
    target_types = {
        "단거리": {"스피드": 2, "파워": 2, "지능": 1, "근성": 1},
        "마일": {"스피드": 2, "파워": 2, "지능": 2},
        "중거리": {"스피드": 2, "스태미나": 1, "파워": 1, "지능": 2},
        "장거리": {"스피드": 2, "스태미나": 2, "파워": 1, "지능": 1},
    }.get(dist_class, {"스피드": 2, "스태미나": 1, "파워": 1, "지능": 2})

    tier_w = {"필수": 36.0, "추천": 24.0, "있으면 좋음": 14.0, "비추": 2.0}
    basket_weights: dict[str, float] = {}
    basket_names: dict[str, str] = {}
    cardable_norms: set[str] = set()
    rare_skills: list[str] = []

    if not deck_rows.empty:
        for _, r in deck_rows.iterrows():
            nk = str(r["_norm"])
            sname = str(r["스킬명"])
            if int(r.get("카드수", 0)) > 0:
                cardable_norms.add(nk)
                basket_weights[nk] = tier_w.get(str(r["추천 등급"]), 10.0)
                basket_names[nk] = sname
            else:
                rare_skills.append(sname)

    # 현재 코스·작전 기준 보너스 시너지 스킬 맵 (번들에서 미리 계산된 값을 우선 사용)
    if synergy_map is None:
        synergy_map = {}
        if not normal_scored.empty:
            for nk, tier, sname in zip(
                normal_scored["_norm"].tolist(),
                normal_scored["추천 등급"].tolist(),
                normal_scored["스킬명"].tolist(),
            ):
                if tier == "필수":
                    synergy_map[nk] = (5.5, sname)
                elif tier == "추천":
                    synergy_map[nk] = (2.6, sname)

    # 카드별 정적 정보(스킬 집합·시너지 보너스)를 1회만 준비해 6회 탐색 비용을 줄인다.
    cardable_set = set(cardable_norms)
    prepared_cards: list[tuple[dict[str, object], str, str, set[str], float, list[str]]] = []
    for card in card_catalog:
        c_skills = card.get("skills_set")
        if not isinstance(c_skills, set):
            c_skills = set(card["skills"])
        bonus_keys = sorted(
            (nk for nk in c_skills if nk in synergy_map and nk not in cardable_set),
            key=lambda k: synergy_map[k][0],
            reverse=True,
        )
        prepared_cards.append(
            (
                card,
                str(card["캐릭터"]),
                str(card["타입"]),
                c_skills,
                sum(synergy_map[k][0] for k in bonus_keys[:4]),
                bonus_keys[:3],
            )
        )

    picked: list[dict[str, object]] = []
    used_chars: set[str] = set()
    if trainee_char:
        used_chars.add(trainee_char.strip())
    type_counts: dict[str, int] = {}
    covered: set[str] = set()

    for _ in range(max_cards):
        best_card = None
        best_score = -1e9
        best_new_cov: set[str] = set()
        best_all_cov: set[str] = set()
        best_bonus: list[str] = []

        for card, c_char, c_type, c_skills, bonus_score, bonus_names in prepared_cards:
            if c_char in used_chars:
                continue

            all_match = cardable_set & c_skills
            new_match = all_match - covered

            # 1) 새로 커버하는 바구니 스킬 점수
            score = sum(basket_weights[nk] for nk in new_match)
            # 2) 이미 커버된 바구니 스킬 중복 보유(힌트 안정성 소폭 가산)
            score += 3.0 * (len(all_match) - len(new_match))
            # 3) 현재 코스·작전 추가 시너지 스킬 (카드별 1회 계산값)
            score += bonus_score
            # 4) 거리별 타입 밸런스 보정
            cur_t = type_counts.get(c_type, 0)
            tgt_t = target_types.get(c_type, 0)
            if cur_t < tgt_t:
                score += 9.5
            elif cur_t >= tgt_t + 1:
                score -= 7.0

            if score > best_score:
                best_score = score
                best_card = card
                best_new_cov = new_match
                best_all_cov = all_match
                best_bonus = bonus_names

        if best_card is None:
            break

        c_char = str(best_card["캐릭터"])
        c_type = str(best_card["타입"])
        used_chars.add(c_char)
        type_counts[c_type] = type_counts.get(c_type, 0) + 1
        covered.update(best_new_cov)

        picked.append({
            "카드명": best_card["카드명"],
            "캐릭터": c_char,
            "타입": c_type,
            "이미지": best_card["이미지"],
            "matched_basket": [basket_names[nk] for nk in best_all_cov],
            "new_basket": [basket_names[nk] for nk in best_new_cov],
            "bonus_skills": [synergy_map[nk][1] for nk in best_bonus if nk in synergy_map],
            "role": "핵심 커버" if best_new_cov else ("중복 보강" if best_all_cov else "시너지 보강"),
        })

    uncovered = [basket_names[nk] for nk in cardable_norms if nk not in covered]
    coverage_pct = (len(covered) / len(cardable_norms) * 100.0) if cardable_norms else 0.0

    return {
        "cards": picked,
        "covered_norms": covered,
        "uncovered_card_skills": uncovered,
        "rare_skills": rare_skills,
        "coverage_pct": round(coverage_pct, 1),
        "cardable_total": len(cardable_norms),
    }


def render_tab4_deck_simulator(
    rare_scored: pd.DataFrame,
    normal_scored: pd.DataFrame,
    scored_combos: pd.DataFrame,
    card_catalog: list[dict[str, object]],
    course: pd.Series,
    profile: dict[str, object],
    mode: str,
    selected_style: str,
    common_pool: pd.DataFrame | None = None,
    distinct_chars: pd.DataFrame | None = None,
    deck_synergy: dict[str, tuple[float, str]] | None = None,
    must_keys: list[str] | None = None,
    recruit_keys: list[str] | None = None,
    picker_labels: dict[str, str] | None = None,
) -> None:
    st.subheader("🧪 스킬 덱 & 예상 승률 · 추천 편성 카드")
    st.caption(
        f"**{course['경기장']} {course['노면']} {int(course['거리(m)']):,}m ({course['거리구분']})** · "
        f"작전 **{selected_style}** · {MODE_SHORT.get(mode, mode)} 기준으로 "
        "원하는 스킬을 담으면 **예상 승률**과 **`10_카드시트` 기반 최적 6장 서포트카드 편성**을 실시간으로 계산합니다."
    )

    # 현재 코스에서 선택 가능한 공용 스킬 통합 카탈로그 (번들에서 미리 정렬·중복 제거된 값을 재사용)
    if common_pool is not None:
        all_pool = common_pool
    else:
        pool_parts = [df for df in (rare_scored, normal_scored) if not df.empty]
        if pool_parts:
            all_pool = pd.concat(pool_parts, ignore_index=True)
            all_pool = all_pool.sort_values(["_tier_rank", "추천 점수"], ascending=[True, False]).drop_duplicates("_norm", keep="first").reset_index(drop=True)
        else:
            all_pool = pd.DataFrame()

    if all_pool.empty:
        st.warning("현재 코스에 분석 가능한 공용 스킬이 없습니다.")
        return

    valid_keys = [str(k) for k in all_pool["_norm"].tolist()]
    valid_key_set = set(valid_keys)

    # 라벨은 번들에서 미리 생성된 값을 재사용하고, 없을 때만 현재 풀에서 만든다.
    if picker_labels is None:
        picker_labels = {}
        for nk, badge, grade, sname, card_cnt in zip(
            all_pool["_norm"].tolist(),
            all_pool["등급 배지"].tolist(),
            all_pool["등급"].tolist(),
            all_pool["스킬명"].tolist(),
            all_pool["카드수"].tolist(),
        ):
            card_txt = f"카드 {int(card_cnt)}장" if int(card_cnt) > 0 else "레어/미등록"
            picker_labels[str(nk)] = f"{badge} [{grade}] {sname} ({card_txt})"

    # 멀티셀렉트 위젯과 skill_deck 상태 동기화
    current_deck: list[str] = list(st.session_state.get("skill_deck") or [])
    st.session_state["deck_picker"] = [k for k in current_deck if k in valid_key_set]

    # ---- 상단 컨트롤: 스킬 담기 검색 + 목표 캐릭터 + 원클릭 버튼 --------------
    top_c1, top_c2 = st.columns([2.2, 1.0], vertical_alignment="bottom")
    with top_c1:
        st.multiselect(
            "스킬 담기 (검색해서 바로 추가·제거)",
            options=valid_keys,
            format_func=lambda nk: picker_labels.get(nk, nk),
            key="deck_picker",
            on_change=_sync_deck_from_picker,
            args=(valid_key_set,),
            placeholder="스킬명을 검색해 바구니에 담거나, Tab 3에서 [+ 담기] 버튼을 눌러 추가하세요...",
        )

    if distinct_chars is None:
        distinct_chars = (
            scored_combos.drop_duplicates(subset=["캐릭터", "승부복"], keep="first").reset_index(drop=True)
            if not scored_combos.empty
            else pd.DataFrame()
        )
    target_char_row: pd.Series | None = None
    trainee_char_name: str | None = None
    with top_c2:
        if not distinct_chars.empty:
            char_opts = list(range(min(20, len(distinct_chars))))
            char_key = f"deck_trainee_{int(course['코스ID'])}_{selected_style}"
            kept_idx = int(_keep(char_key, 0))
            kept_idx = min(max(kept_idx, 0), len(char_opts) - 1)
            chosen_idx = st.selectbox(
                "목표 육성 캐릭터",
                options=char_opts,
                index=kept_idx,
                format_func=lambda i: f"{distinct_chars.iloc[i]['캐릭터']} ({distinct_chars.iloc[i]['승부복']})",
                key=char_key,
            )
            _remember(char_key, int(chosen_idx))
            target_char_row = distinct_chars.iloc[int(chosen_idx)]
            trainee_char_name = str(target_char_row["캐릭터"])

    # 원클릭 빠른 구성 버튼 3개
    # '필수 스킬 자동 담기': 공용 레어·일반의 필수 등급 스킬을 모두 담는다.
    if must_keys is None:
        must_keys = list(dict.fromkeys(
            rare_scored.loc[rare_scored["추천 등급"] == "필수", "_norm"].tolist()
            + normal_scored.loc[normal_scored["추천 등급"] == "필수", "_norm"].tolist()
        ))
    auto_keys = list(must_keys)
    if not auto_keys:
        auto_keys = all_pool[all_pool["추천 등급"].isin(["필수", "추천"])]["_norm"].tolist()[:6]

    # '+3 보강': 번들에서 미리 뽑아둔 필수→추천 순서에서 아직 담지 않은 스킬 3개
    if recruit_keys is None:
        recruit_keys = all_pool[all_pool["추천 등급"].isin(["필수", "추천"])]["_norm"].tolist()
    current_deck_set = set(current_deck)
    extra_keys = [nk for nk in recruit_keys if nk not in current_deck_set][:3]

    b1, b2, b3 = st.columns(3)
    with b1:
        st.button(
            "⚡ 필수 스킬 자동 담기",
            type="primary",
            on_click=_set_deck_skills,
            args=(auto_keys,),
            width="stretch",
        )
    with b2:
        st.button(
            "✨ 추천 스킬 +3 보강",
            on_click=_add_deck_skills,
            args=(extra_keys,),
            disabled=len(extra_keys) == 0,
            width="stretch",
        )
    with b3:
        st.button(
            "🗑️ 덱 비우기",
            on_click=_clear_deck,
            disabled=len(current_deck) == 0,
            width="stretch",
        )

    # 현재 바구니에 담긴 스킬 DataFrame 구성
    deck_key_list = [k for k in (st.session_state.get("skill_deck") or []) if k in valid_key_set]
    outside_keys = [k for k in (st.session_state.get("skill_deck") or []) if k not in valid_key_set]
    deck_rows = all_pool[all_pool["_norm"].isin(deck_key_list)].copy()
    if not deck_rows.empty:
        deck_rows = deck_rows.sort_values(["_tier_rank", "추천 점수"], ascending=[True, False]).reset_index(drop=True)

    st.divider()

    # ---- 담은 스킬 바구니 표시 -----------------------------------------------
    st.markdown(f"##### 🧺 담은 스킬 바구니 ({len(deck_rows)}개)")
    if outside_keys:
        st.caption(f"※ 다른 거리·마장에서 담아둔 {len(outside_keys)}개 스킬은 현재 코스 조건에 맞지 않아 시뮬레이션에서 제외되었습니다.")

    if deck_rows.empty:
        st.markdown(
            '<div class="deck-tray-empty">아직 담긴 스킬이 없습니다.<br>'
            '위 검색창에서 스킬을 선택하거나 <b>[⚡ 필수 스킬 자동 담기]</b> 버튼 또는 Tab 3의 <b>[+ 담기]</b> 버튼을 눌러 스킬을 담아보세요.</div>',
            unsafe_allow_html=True,
        )
        # 빈 덱에서는 승률 게이지·6장 카드·진단을 계산/렌더링하지 않아 '덱 비우기' 반응이 빨라집니다.
        return

    chip_cols_n = 3
    for start in range(0, len(deck_rows), chip_cols_n):
        sub_rows = deck_rows.iloc[start : start + chip_cols_n]
        cols = st.columns(chip_cols_n)
        for col, (_, r) in zip(cols, sub_rows.iterrows()):
            nk = str(r["_norm"])
            with col:
                st.button(
                    f"{r['등급 배지']}  {r['스킬명']}   ✕",
                    key=f"deck_rm_{nk}",
                    on_click=_toggle_deck_skill,
                    args=(nk,),
                    width="stretch",
                )

    st.divider()

    # ---- 예상 승률 시뮬레이션 & 진단 -----------------------------------------
    # 덱 구성이 그대로인 재실행(탭 이동·표시 옵션 변경 등)에서는 계산 결과를 재사용한다.
    calc_key = (
        _ENGINE_CACHE_VERSION,
        tuple(sorted(deck_key_list)),
        int(course["코스ID"]),
        mode,
        selected_style,
        str(course["거리구분"]),
        trainee_char_name or "",
    )
    calc_cache: dict[tuple, tuple[dict[str, object], dict[str, object]]] = (
        st.session_state.setdefault("_deck_calc_cache", {})
    )
    cached_calc = calc_cache.get(calc_key)
    if cached_calc is None:
        sim = simulate_deck_win_rate(deck_rows, target_char_row, profile, mode, selected_style)
        deck_rec = recommend_support_deck(
            deck_rows=deck_rows,
            normal_scored=normal_scored,
            card_catalog=card_catalog,
            dist_class=str(course["거리구분"]),
            trainee_char=trainee_char_name,
            max_cards=6,
            synergy_map=deck_synergy,
        )
        while len(calc_cache) >= 24:
            calc_cache.pop(next(iter(calc_cache)))
        calc_cache[calc_key] = (sim, deck_rec)
    else:
        sim, deck_rec = cached_calc

    st.markdown("##### 📈 예상 승률 시뮬레이션 & 덱 진단")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("1위 우승률", f"{sim['win_prob']:.1f}%")
    m2.metric("1~3위 입상률", f"{sim['top3_prob']:.1f}%")
    m3.metric("덱 완성도", str(sim["grade"]))
    cov_txt = f"{deck_rec['coverage_pct']:.0f}%" if deck_rec["cardable_total"] > 0 else "-"
    m4.metric("카드 커버리지", cov_txt)
    st.caption(
        "※ 최신 트렌드(스킬 50개 내외 기본 탑재)를 반영해 승률·입상률을 하향 보정했습니다. "
        "코스·환경 조건 일반 스킬은 추천 등급을 유지하되 승률 기여도만 약하게 반영합니다."
    )

    # ---- 레이스 모드별 안정권 배지 -------------------------------------------
    safety = str(sim.get("safety") or "")
    if safety:
        if mode == MODE_LOH:
            crit_txt = (
                f"1위 {sim['win_prob']:.1f}% (85%↑) · "
                f"1~3위 {sim['top3_prob']:.1f}% (95%↑) 중 하나 충족"
            )
        else:
            crit_txt = f"1위 우승률 {sim['win_prob']:.1f}% (90%↑) 충족"
        st.markdown(
            f"""
            <div class="safety-badge">
              <span class="safety-icon">🏅</span>
              <span class="safety-text">{_escape_html(safety)}</span>
              <span class="safety-sub">{_escape_html(MODE_SHORT.get(mode, mode))} · {_escape_html(crit_txt)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    g_col, info_col = st.columns([1.0, 1.55], vertical_alignment="center")

    with g_col:
        win_val = float(sim["win_prob"])
        bar_color = "#16A34A" if win_val >= 60 else ("#2563EB" if win_val >= 40 else "#F59E0B")
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=win_val,
                number={"suffix": "%", "font": {"size": 36, "color": "#0F172A"}},
                title={"text": f"예상 우승률 (1위 · {MODE_SHORT.get(mode, mode)})", "font": {"size": 13, "color": "#475569"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#CBD5E1"},
                    "bar": {"color": bar_color, "thickness": 0.72},
                    "bgcolor": "#F1F5F9",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 25], "color": "#FEF2F2"},
                        {"range": [25, 50], "color": "#EFF6FF"},
                        {"range": [50, 100], "color": "#F0FDF4"},
                    ],
                },
            )
        )
        gauge.update_layout(height=230, margin=dict(l=22, r=26, t=38, b=10), paper_bgcolor="#FFFFFF")
        st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False, "responsive": True})

    with info_col:
        pcov = sim["phase_cov"]
        st.markdown(
            f"""
            <div style="margin: 4px 0 12px 0;">
              <div class="coverage-title" style="font-size:0.80rem;font-weight:700;color:#475569;margin-bottom:6px;">
                구간별 스킬 전력 커버리지 (초반 {pcov['초반']:.0f}% · 중반 {pcov['중반']:.0f}% · 종반 {pcov['종반']:.0f}%)
              </div>
              <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;">
                <div>
                  <div class="phase-mini-bar"><div style="width:{pcov['초반']}%;background:{PHASE_COLORS['초반']};"></div></div>
                  <div class="phase-mini-lbl">초반 전개</div>
                </div>
                <div>
                  <div class="phase-mini-bar"><div style="width:{pcov['중반']}%;background:{PHASE_COLORS['중반']};"></div></div>
                  <div class="phase-mini-lbl">중반 위치선정</div>
                </div>
                <div>
                  <div class="phase-mini-bar"><div style="width:{pcov['종반']}%;background:{PHASE_COLORS['종반']};"></div></div>
                  <div class="phase-mini-lbl">종반 스퍼트</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        diag_html = "<br>".join(_escape_html(d) for d in sim["diagnostics"])
        st.markdown(f'<div class="diag-box">{diag_html}</div>', unsafe_allow_html=True)

    st.caption("※ 예상 승률은 담은 스킬의 코스·모드·각질 적합도와 구간 시너지를 종합한 시뮬레이션 추정치입니다.")

    st.divider()

    # ---- 추천 편성 서포트카드 (최적 6장 자동 편성) ----------------------------
    st.markdown("##### 🃏 추천 편성 서포트카드 (최적 6장 자동 편성)")
    trainee_note = f" · 육성 캐릭터 `{trainee_char_name}` 동일 인물 카드 제외" if trainee_char_name else ""
    if deck_rec["cardable_total"] > 0:
        st.caption(
            f"담은 카드 등록 스킬 **{deck_rec['cardable_total']}개** 중 "
            f"**{len(deck_rec['covered_norms'])}개 ({deck_rec['coverage_pct']:.0f}%)** 를 획득하도록 "
            f"{course['거리구분']} 권장 타입 밸런스·중복 캐릭터 금지 기준으로 자동 편성했습니다.{trainee_note}"
        )
    else:
        st.caption(
            f"현재 바구니에 카드 등록 일반 스킬이 없어, **{course['경기장']} {course['노면']} {int(course['거리(m)']):,}m · {selected_style}** "
            f"기준 최고 시너지 6장 편성을 제안합니다.{trainee_note}"
        )

    rec_cards = deck_rec["cards"]
    if not rec_cards:
        st.info("`10_카드시트.csv` 데이터가 없어 추천 편성 카드를 표시할 수 없습니다.")
    else:
        for row_start in range(0, len(rec_cards), 3):
            row_slice = rec_cards[row_start : row_start + 3]
            cols = st.columns(3)
            for idx_offset, (col, card) in enumerate(zip(cols, row_slice)):
                slot_no = row_start + idx_offset + 1
                t_color = CARD_TYPE_COLOR.get(str(card["타입"]), "#475467")
                matched_chips = "".join(
                    f'<span class="form-skill-chip">✓ {_escape_html(s)}</span>'
                    for s in card["matched_basket"]
                )
                bonus_chips = "".join(
                    f'<span class="form-skill-bonus">+ {_escape_html(s)}</span>'
                    for s in card["bonus_skills"][:2]
                )
                chips_block = matched_chips + bonus_chips
                if not chips_block:
                    chips_block = '<span class="form-skill-bonus">타입 밸런스 보강</span>'

                with col:
                    st.markdown(
                        f"""
                        <div class="form-card">
                          <div class="form-card-head">
                            <span>SLOT {slot_no} · {_escape_html(card['role'])}</span>
                            <span class="form-card-type" style="background:{t_color};">
                              {_escape_html(card['타입'])}
                            </span>
                          </div>
                          <div class="form-card-body">
                            <img src="{_escape_html(card['이미지'])}"
                                 alt="{_escape_html(card['카드명'])}"
                                 loading="lazy" decoding="async"
                                 referrerpolicy="no-referrer" />
                            <div class="form-card-name">{_escape_html(card['카드명'])}</div>
                            <div class="form-card-chips">{chips_block}</div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        notes: list[str] = []
        if deck_rec["uncovered_card_skills"]:
            notes.append(f"미커버 일반 스킬(6장 초과): **{', '.join(deck_rec['uncovered_card_skills'])}** (인자 계승 권장)")
        if deck_rec["rare_skills"]:
            notes.append(f"레어 스킬(별도 레어 이벤트/각성 필요): **{', '.join(deck_rec['rare_skills'])}**")
        if notes:
            st.caption(" · ".join(notes))


# -----------------------------------------------------------------------------
# 14. 계산 캐시 계층 — 덱 담기 등 상호작용 시 무거운 재계산을 생략
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_combo_count(combo_path: str) -> int:
    return int(len(load_combos(combo_path)))


@st.cache_data(show_spinner=False)
def load_card_count(card_path: str) -> int:
    if not card_path:
        return 0
    _, _, count = load_support_cards(card_path)
    return int(count)


@st.cache_data(show_spinner=False)
def load_combos_styled(combo_path: str, charskill_path: str) -> pd.DataFrame:
    """선택조합 + 캐릭터 스킬 태그 병합 결과를 캐싱(작전 전환 시 재사용)."""
    combos_raw = load_combos(combo_path)
    char_skills = (
        load_char_skills(charskill_path)
        if charskill_path
        else pd.DataFrame(columns=["캐릭터", "스킬명"])
    )
    return attach_style_tags(combos_raw, char_skills)


def _compute_engine_bundle(
    course_id: int,
    mode: str,
    selected_style: str,
    season: str,
    weather: str,
    ground: str,
) -> dict[str, object]:
    """
    코스·모드·작전·환경 조합에 대한 모든 분석 결과를 한 번에 계산한다.

    덱 담기/빼기 같은 상호작용은 이 키들이 변하지 않으므로, 재실행 시
    조합 태깅·스킬 풀 구성·스킬 채점(합계 약 1.1초)을 건너뛰고 캐시를 재사용한다.
    """
    resolved = {name: _resolve_csv_path(name) for name in REQUIRED_FILES}
    combos_path = str(resolved[F_COMBO])
    course_path = str(resolved[F_COURSE])
    section_path = str(resolved[F_SECTION])
    skill_path = str(resolved[F_SKILL])
    dist_path = str(resolved[F_DIST])
    charskill_path = _resolve_csv_path(F_CHARSKILL)
    card_path = _resolve_csv_path(F_CARD)

    courses = load_courses(course_path)
    sections = load_sections(section_path)
    skill_db = load_skill_db(skill_path)
    dist = load_dist_skills(dist_path, skill_path)
    # 06_스킬별코스가 있으면 선택 코스의 실제 구간 비중으로 07의 거리 평균값을 덮어쓴다.
    course_skill_path = _resolve_csv_path(F_COURSE_SKILL)
    if course_skill_path:
        course_phases = load_course_skill_phases(str(course_skill_path))
        dist = apply_course_skill_phases(dist, course_phases, course_id)
    card_db, card_catalog, _card_count = (
        load_support_cards(str(card_path)) if card_path else ({}, [], 0)
    )

    course = courses[courses["코스ID"] == course_id].iloc[0]
    profile = compute_course_profile(
        course, sections, mode, season=season, weather=weather, ground=ground
    )

    combos = load_combos_styled(
        combos_path, str(charskill_path) if charskill_path else ""
    )
    style_mask = combos["_tags"].apply(lambda tags: selected_style in tags)
    scored_combos, thresholds = score_combos(combos[style_mask].copy(), profile)

    distance_class = str(course["거리구분"])
    common_rare_pool, common_normal_pool = build_common_skill_pools(
        dist, skill_db, card_db, course
    )
    unique_raw = dist[
        (dist["is_unique_evo"]) & (dist["거리구분"] == distance_class)
    ].copy()

    rare_scored = score_and_classify_skills(
        common_rare_pool, is_unique_mode=False, profile=profile, mode=mode, selected_style=selected_style
    )
    normal_scored = score_and_classify_skills(
        common_normal_pool, is_unique_mode=False, profile=profile, mode=mode, selected_style=selected_style
    )
    unique_scored = score_and_classify_skills(
        unique_raw, is_unique_mode=True, profile=profile, mode=mode, selected_style=selected_style
    )

    # 덱 담기 재실행 시 매번 반복되던 정렬·중복 제거·시너지 맵 생성을 여기서 1회만 수행한다.
    common_pool = (
        pd.concat([rare_scored, normal_scored], ignore_index=True)
        .sort_values(["_tier_rank", "추천 점수"], ascending=[True, False])
        .drop_duplicates("_norm", keep="first")
        .reset_index(drop=True)
    )
    if not scored_combos.empty:
        distinct_chars = (
            scored_combos.drop_duplicates(subset=["캐릭터", "승부복"], keep="first")
            .reset_index(drop=True)
        )
    else:
        distinct_chars = scored_combos

    deck_synergy: dict[str, tuple[float, str]] = {}
    if not normal_scored.empty:
        for nk, tier, sname in zip(
            normal_scored["_norm"].tolist(),
            normal_scored["추천 등급"].tolist(),
            normal_scored["스킬명"].tolist(),
        ):
            if tier == "필수":
                deck_synergy[nk] = (5.5, sname)
            elif tier == "추천":
                deck_synergy[nk] = (2.6, sname)

    # '필수 스킬 자동 담기'·'+3 보강' 버튼이 매 rerun마다 DataFrame을 다시 필터링하지 않도록 미리 뽑아 둔다.
    must_keys = list(dict.fromkeys(
        rare_scored.loc[rare_scored["추천 등급"] == "필수", "_norm"].tolist()
        + normal_scored.loc[normal_scored["추천 등급"] == "필수", "_norm"].tolist()
    ))
    recruit_keys = common_pool.loc[
        common_pool["추천 등급"].isin(["필수", "추천"]), "_norm"
    ].tolist()

    # 덱 검색 multiselect의 218개 옵션 라벨을 매 rerun마다 다시 만들지 않도록 1회 생성
    picker_labels: dict[str, str] = {}
    for nk, badge, grade, sname, card_cnt in zip(
        common_pool["_norm"].tolist(),
        common_pool["등급 배지"].tolist(),
        common_pool["등급"].tolist(),
        common_pool["스킬명"].tolist(),
        common_pool["카드수"].tolist(),
    ):
        card_txt = f"카드 {int(card_cnt)}장" if int(card_cnt) > 0 else "레어/미등록"
        picker_labels[str(nk)] = f"{badge} [{grade}] {sname} ({card_txt})"

    return {
        "profile": profile,
        "scored_combos": scored_combos,
        "thresholds": thresholds,
        "rare_scored": rare_scored,
        "normal_scored": normal_scored,
        "unique_scored": unique_scored,
        "card_catalog": card_catalog,
        "common_pool": common_pool,
        "distinct_chars": distinct_chars,
        "deck_synergy": deck_synergy,
        "must_keys": must_keys,
        "recruit_keys": recruit_keys,
        "picker_labels": picker_labels,
    }


_ENGINE_CACHE_KEY = "_engine_bundle_cache"
_ENGINE_CACHE_LIMIT = 8
# 스코어링 로직이 바뀌면 세션 캐시를 자동 무효화하기 위한 버전 태그
_ENGINE_CACHE_VERSION = "2026-11-28-course06-phase-override"


def compute_engine_bundle(
    course_id: int,
    mode: str,
    selected_style: str,
    season: str,
    weather: str,
    ground: str,
) -> dict[str, object]:
    """세션 메모리 캐시(직렬화 없음)로 분석 결과를 재사용해 덱 담기 반응 속도를 높인다."""
    key = (_ENGINE_CACHE_VERSION, course_id, mode, selected_style, season, weather, ground)
    cache: dict[tuple, dict[str, object]] = st.session_state.setdefault(_ENGINE_CACHE_KEY, {})
    bundle = cache.get(key)
    if bundle is None:
        bundle = _compute_engine_bundle(course_id, mode, selected_style, season, weather, ground)
        while len(cache) >= _ENGINE_CACHE_LIMIT:
            cache.pop(next(iter(cache)))
        cache[key] = bundle
    return bundle


# -----------------------------------------------------------------------------
# 15. 메인
# -----------------------------------------------------------------------------
def main() -> None:
    _style_css()

    resolved = {name: _resolve_csv_path(name) for name in REQUIRED_FILES}
    missing = [name for name, path in resolved.items() if path is None]
    if missing:
        st.error(
            "필수 CSV 파일을 찾을 수 없습니다.\n\n"
            f"- 앱 위치: `{DATA_DIR}`\n"
            f"- 누락 파일: `{', '.join(missing)}`\n\n"
            "CSV 5종을 app.py와 같은 폴더에 두고 다시 실행해 주세요."
        )
        st.stop()

    card_path = _resolve_csv_path(F_CARD)

    with st.spinner("우마무스메 데이터셋을 불러오는 중..."):
        courses = load_courses(str(resolved[F_COURSE]))
        sections = load_sections(str(resolved[F_SECTION]))
        combo_count = load_combo_count(str(resolved[F_COMBO]))
        card_count = load_card_count(str(card_path) if card_path else "")

    defaults: dict[str, object] = {
        "venue_sel": "도쿄",
        "surface_sel": "잔디",
        "distance_sel": 2400,
        "season_sel": "봄",
        "weather_sel": "맑음",
        "ground_sel": "양호",
        "mode_sel": MODE_CM,
        "style_pills": "선행",
        "skill_deck": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    controls = render_sidebar(courses, combo_count, card_count)
    course: pd.Series = controls["course"]  # type: ignore[assignment]
    mode: str = controls["mode"]  # type: ignore[assignment]
    selected_style: str = controls["selected_style"]  # type: ignore[assignment]
    season: str = controls["season"]  # type: ignore[assignment]
    weather: str = controls["weather"]  # type: ignore[assignment]
    ground: str = controls["ground"]  # type: ignore[assignment]

    engine = compute_engine_bundle(
        int(course["코스ID"]), mode, selected_style, season, weather, ground
    )
    course_profile: dict[str, object] = engine["profile"]  # type: ignore[assignment]
    scored_combos: pd.DataFrame = engine["scored_combos"]  # type: ignore[assignment]
    thresholds: dict[str, float] = engine["thresholds"]  # type: ignore[assignment]
    rare_scored: pd.DataFrame = engine["rare_scored"]  # type: ignore[assignment]
    normal_scored: pd.DataFrame = engine["normal_scored"]  # type: ignore[assignment]
    unique_scored: pd.DataFrame = engine["unique_scored"]  # type: ignore[assignment]
    card_catalog: list[dict[str, object]] = engine["card_catalog"]  # type: ignore[assignment]

    render_header(course, mode, selected_style, course_profile)

    # 비활성 탭은 렌더링하지 않아 인터렉션(담기/비우기/+3 등) rerun 비용을 크게 줄입니다.
    nav_items = [
        "🏆 추천 캐릭터 조합",
        "📐 코스 지형 · 종반 분석",
        "⚡ 맞춤 스킬 추천",
        "🧪 스킬 덱 · 편성 카드",
    ]
    active_nav = st.segmented_control(
        "메인 탭",
        options=nav_items,
        default=nav_items[0],
        key="main_nav",
        label_visibility="collapsed",
        width="stretch",
    )
    active_nav = active_nav or nav_items[0]

    if active_nav == nav_items[0]:
        render_tab1(scored_combos, thresholds, course, mode, selected_style)
    elif active_nav == nav_items[1]:
        render_tab2(course, sections)
    elif active_nav == nav_items[2]:
        render_tab3(rare_scored, normal_scored, unique_scored, course, mode, selected_style)
    else:
        render_tab4_deck_simulator(
            rare_scored=rare_scored,
            normal_scored=normal_scored,
            scored_combos=scored_combos,
            card_catalog=card_catalog,
            course=course,
            profile=course_profile,
            mode=mode,
            selected_style=selected_style,
            common_pool=engine["common_pool"],  # type: ignore[arg-type]
            distinct_chars=engine["distinct_chars"],  # type: ignore[arg-type]
            deck_synergy=engine["deck_synergy"],  # type: ignore[arg-type]
            must_keys=engine["must_keys"],  # type: ignore[arg-type]
            recruit_keys=engine["recruit_keys"],  # type: ignore[arg-type]
            picker_labels=engine["picker_labels"],  # type: ignore[arg-type]
        )

    st.divider()
    st.caption(
        "데이터: 우마무스메 정보 CSV (코스·조합·스킬·06 코스별 발동·10_카드시트 연동) · "
        "코스·각질·마장 자동 가중치 엔진 · Plotly & Streamlit"
    )


if __name__ == "__main__":
    main()
