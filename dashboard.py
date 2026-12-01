
"""
Trailer Lab - 영화 예고편 분석 및 MPI 흥행 평가

기능
1. 프로젝트 개요
2. 분석 파이프라인
3. 데이터 관리
4. 모델 결과표
5. 종합 결과 해석
6. 신규 영화 시연 - MP4 및 전처리 데이터 분석
7. MPI 흥행 평가 - 별도 결과 보고서

기존 모듈
- logistic_analysis.py
- optimize_models.py
- trailer_analyzer.py
"""

from pathlib import Path
from tempfile import NamedTemporaryFile
from io import BytesIO
from html import escape
import json

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as render_html

from logistic_analysis import load_experiments
from optimize_models import (
    OUT,
    MODEL_DIR,
    SEARCH_COMBINATIONS,
    evaluate_experiment,
    save_trained_model,
    load_trained_model,
)
from trailer_analyzer import analyze_trailer


# ============================================================
# 1. 기본 설정 및 화면 디자인
# ============================================================

st.set_page_config(
    page_title="Trailer Lab | MPI 흥행 평가",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>

/* 전체 색상 */
.stApp {
    background-color: #15171d;
    color: #edf2fc;
}

/* 가장 중요: 상단 메뉴바 아래에 본문 배치 */
[data-testid="stMainBlockContainer"] {
    max-width: 1450px !important;
    padding-top: 6rem !important;
    padding-bottom: 3rem !important;
}

/* 기존 Streamlit 구조에도 적용 */
.stMain .block-container,
section.main .block-container {
    max-width: 1450px !important;
    padding-top: 6rem !important;
    padding-bottom: 3rem !important;
}

/* 상단 헤더 유지 */
[data-testid="stHeader"] {
    background: #15171d !important;
}

/* 사이드바 */
[data-testid="stSidebar"] {
    background: #20242e;
    border-right: 1px solid #343b49;
}

/* 제목 */
h1 {
    font-size: 2rem !important;
    font-weight: 800 !important;
    line-height: 1.4 !important;
    margin: 0 0 0.4rem !important;
    padding: 0.2rem 0 !important;
    color: #f5f7ff !important;
    overflow: visible !important;
}

h2, h3 {
    color: #f2f5fc !important;
}

/* 제목 wrapper */
[data-testid="stHeadingWithActionElements"] {
    overflow: visible !important;
}

/* 설명 */
.tl-subtitle {
    font-size: 0.91rem;
    color: #a8b5ca;
    margin-bottom: 1.5rem;
    line-height: 1.6;
}

/* 카드 */
.tl-card {
    background: #1e222b;
    border: 1px solid #353e4d;
    border-radius: 13px;
    padding: 17px;
    margin-bottom: 13px;
}

.tl-card-title {
    font-size: 1.06rem;
    font-weight: 760;
    color: #f3f6fc;
    margin-bottom: 13px;
}

.tl-card-tag {
    float: right;
    color: #a9bbff;
    font-size: 0.75rem;
    font-weight: 700;
}

/* 정보 행 */
.tl-row {
    display: flex;
    justify-content: space-between;
    align-items: start;
    gap: 12px;
    padding: 8px 0;
    border-bottom: 1px solid #323b49;
    font-size: 0.86rem;
}

.tl-row span:first-child {
    color: #b6c1d7;
}

.tl-row span:last-child {
    color: #f0f4fd;
    font-weight: 650;
    text-align: right;
}

.tl-muted {
    font-size: 0.8rem;
    color: #9eacc5;
    line-height: 1.6;
}

.tl-section {
    font-size: 1.15rem;
    font-weight: 800;
    color: #f5f7ff;
    margin: 20px 0 12px;
}

/* 지표 카드 */
[data-testid="stMetric"] {
    background: #202530;
    border: 1px solid #353f50;
    border-radius: 12px;
    padding: 15px;
}

/* 입력 요소 */
.stSelectbox [data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input {
    background-color: #252a33;
    color: #f4f6fc;
}

/* 파일 업로드 */
[data-testid="stFileUploader"] {
    background: #1d222b;
    border-radius: 12px;
}

/* 표 */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

/* 작은 화면 */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding-top: 5rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    h1 {
        font-size: 1.65rem !important;
    }
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# 2. 공통 설정
# ============================================================

MODEL_LABELS = {
    "baseline": "기존 L2 모델",
    "l1": "L1 정규화 모델",
    "optimized": "최적화 모델",
}

VIDEO_FEATURES = [
    "cuts_per_minute",
    "dark_frame_ratio_pct",
    "mean_text_area_ratio_pct",
]

AREAS = {
    "WHO": (
        "배우 및 감독",
        [
            ("collab_bep_profit_estimate_eok",
             "배우·감독 협업 BEP 추정 성과", "억 원"),
            ("director_mean_past_gross_eok",
             "감독 과거 평균 매출", "억 원"),
            ("top3_actor_past_gross_eok",
             "주연 3인 과거 매출", "억 원"),
            ("actor_tenure_mean",
             "배우 평균 경력", "년"),
            ("actor_director_collab_mean",
             "배우·감독 평균 협업", "회"),
            ("actor_action_count_sum",
             "주연 액션 출연 합계", "회"),
            ("actor_romance_count_sum",
             "주연 로맨스 출연 합계", "회"),
        ],
    ),
    "WHEN": (
        "개봉 시점 및 시장",
        [
            ("winter_release", "겨울 개봉", "bool"),
            ("prior_genre_bep_achievement_ratio",
             "전년도 동일 장르 BEP 달성 비율", "ratio"),
        ],
    ),
    "WHAT": (
        "예고편 영상",
        [
            ("cuts_per_minute", "분당 컷 전환", "회/분"),
            ("dark_frame_ratio_pct", "어두운 프레임 비율", "%"),
            ("mean_text_area_ratio_pct",
             "평균 텍스트 면적 비율", "%"),
        ],
    ),
    "ONLINE": (
        "온라인 반응",
        [
            ("comment_positive_ratio", "긍정 댓글 비율", "ratio"),
            ("comment_negative_ratio", "부정 댓글 비율", "ratio"),
            ("search_trend_change", "검색 관심도 변화", ""),
            ("search_peak_day", "검색 관심도 최고점", "일"),
        ],
    ),
}

FEATURE_NAMES = {
    feature: label
    for _, (_, items) in AREAS.items()
    for feature, label, _ in items
}


# ============================================================
# 3. 공통 UI 함수
# ============================================================

def page_title(title, subtitle=""):
    """
    Streamlit 기본 제목 사용.
    사용자 정의 div 제목이 헤더 뒤로 잘리는 문제를 줄임.
    """
    st.title(title)

    if subtitle:
        st.markdown(
            f'<div class="tl-subtitle">{escape(subtitle)}</div>',
            unsafe_allow_html=True,
        )


def safe(value):
    return escape(str(value), quote=True)


def format_value(value, unit=""):
    if pd.isna(value):
        return "—"

    if unit == "bool":
        return "예" if float(value) >= 0.5 else "아니오"

    if unit == "ratio":
        return f"{float(value) * 100:.1f}%"

    if isinstance(value, (float, int, np.number)):
        return f"{float(value):,.2f}{unit}"

    return str(value)


def html_row(label, value):
    return (
        '<div class="tl-row">'
        f'<span>{safe(label)}</span>'
        f'<span>{safe(value)}</span>'
        '</div>'
    )


def html_card(title, content, tag=""):
    return (
        '<div class="tl-card">'
        '<div class="tl-card-title">'
        f'{safe(title)}'
        f'<span class="tl-card-tag">{safe(tag)}</span>'
        '</div>'
        f'{content}'
        '</div>'
    )


def show_card(title, content, tag=""):
    st.markdown(
        html_card(title, content, tag),
        unsafe_allow_html=True,
    )


def download_csv(df, filename, key):
    st.download_button(
        "📥 CSV 다운로드",
        data=df.to_csv(
            index=False,
            na_rep="null",
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


# ============================================================
# 4. MPI 반원형 게이지
# ============================================================

def mpi_gauge_html(score):
    score = float(np.clip(score, 0, 100))
    progress = 251.3 * score / 100

    return f"""
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<style>
html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    background: transparent;
    overflow: hidden;
}}

.container {{
    width: 100%;
    height: 205px;
    display: flex;
    justify-content: center;
    align-items: center;
}}

svg {{
    width: 100%;
    max-width: 350px;
    height: 195px;
}}
</style>
</head>

<body>
<div class="container">
<svg viewBox="0 0 320 190">

<path
    d="M35 150 A125 125 0 0 1 285 150"
    stroke="#3a4558"
    fill="none"
    stroke-width="17"
/>

<path
    d="M35 150 A125 125 0 0 1 285 150"
    stroke="#91adff"
    fill="none"
    stroke-width="17"
    stroke-linecap="round"
    stroke-dasharray="{progress:.2f} 400"
/>

<text
    x="160"
    y="112"
    text-anchor="middle"
    fill="#f5f7ff"
    font-size="47"
    font-weight="750"
>{score:.1f}</text>

<text
    x="160"
    y="140"
    text-anchor="middle"
    fill="#b2bfd7"
    font-size="13"
>MPI 점수</text>

<text x="30" y="180" fill="#9dabbd" font-size="12">0</text>
<text x="283" y="180" fill="#9dabbd" font-size="12">100</text>

</svg>
</div>
</body>
</html>
"""


# ============================================================
# 5. 엑셀 / CSV 읽기
# ============================================================

def read_uploaded_table(uploaded):
    content = uploaded.getvalue()

    if uploaded.name.lower().endswith(".csv"):
        for encoding in ("utf-8-sig", "cp949"):
            try:
                return pd.read_csv(
                    BytesIO(content),
                    encoding=encoding,
                    na_values=["null", "NULL", ""],
                    dtype={"movie_code": "string"},
                )
            except UnicodeError:
                continue

        raise ValueError("CSV 인코딩을 확인하세요.")

    book = pd.ExcelFile(BytesIO(content))

    sheet = (
        "학습데이터"
        if "학습데이터" in book.sheet_names
        else book.sheet_names[0]
    )

    return pd.read_excel(
        book,
        sheet_name=sheet,
        na_values=["null", "NULL", ""],
        dtype={"movie_code": "string"},
    )


def prepare_new_data(data, exp):
    df = data.dropna(how="all").reset_index(drop=True).copy()
    df.columns = df.columns.astype(str).str.strip()

    if df.empty:
        raise ValueError("분석할 영화가 없습니다.")

    if df.columns.duplicated().any():
        raise ValueError("중복 컬럼명이 있습니다.")

    if "movie_title" not in df:
        raise ValueError("movie_title 컬럼이 필요합니다.")

    titles = df["movie_title"].astype("string").str.strip()

    if titles.isna().any() or titles.eq("").any():
        raise ValueError("영화 제목이 비어 있습니다.")

    if titles.duplicated().any():
        raise ValueError("영화 제목이 중복됩니다.")

    training_titles = set(
        exp["df"]["movie_title"].astype(str).str.strip()
    )

    overlap = set(titles.astype(str)) & training_titles

    if overlap:
        raise ValueError(
            "학습 영화와 중복됩니다: "
            + ", ".join(sorted(overlap))
        )

    missing_columns = [
        feature
        for feature in exp["features"]
        if feature not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "필요한 특징 컬럼이 없습니다: "
            + ", ".join(missing_columns)
        )

    X = df[exp["features"]].copy()

    for feature in X.columns:
        if str(X[feature].dtype) in ("object", "string"):
            X[feature] = (
                X[feature]
                .astype("string")
                .str.replace(",", "", regex=False)
            )

        X[feature] = pd.to_numeric(
            X[feature],
            errors="raise",
        )

    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("무한대 특징값이 있습니다.")

    if X.isna().all(axis=1).any():
        raise ValueError("모든 특징이 null인 영화가 있습니다.")

    return df, titles, X


# ============================================================
# 6. 모델 결과 읽기
# ============================================================

@st.cache_data(show_spinner=False)
def cached_result(path, modified_time):
    return pd.read_csv(path, encoding="utf-8-sig")


def get_result(filename):
    path = OUT / filename

    if not path.exists():
        return None

    return cached_result(
        str(path),
        path.stat().st_mtime_ns,
    )


# ============================================================
# 7. 기존 영화 유사도 비교
# ============================================================

def find_similar_movies(exp, X_new, count=5):
    train = exp["X"]
    row = X_new.iloc[0]

    features = [
        feature
        for feature in exp["features"]
        if (
            pd.notna(row[feature])
            and train[feature].notna().sum() >= 3
        )
    ]

    if not features:
        return None

    median = train[features].median()
    std = train[features].std().replace(0, np.nan).fillna(1)

    distance = np.sqrt(
        (
            (
                (train[features].fillna(median) - row[features])
                / std
            ) ** 2
        ).mean(axis=1)
    )

    ids = distance.nsmallest(count).index

    return pd.DataFrame({
        "기존 영화": exp["df"].loc[ids, "movie_title"].values,
        "실제 BEP": np.where(
            exp["y"].loc[ids].values == 1,
            "달성",
            "미달",
        ),
        "특징 거리": distance.loc[ids].round(2).values,
    })


# ============================================================
# 8. 특징 기여도
# ============================================================

def get_contributions(payload, X_new, exp):
    try:
        model = payload["model"]
        imputer = model.named_steps["imputer"]
        scaler = model.named_steps["scaler"]
        logistic = model.named_steps["logistic"]

        transformed = imputer.transform(
            X_new[exp["features"]]
        )

        values = np.asarray(
            scaler.transform(transformed)
        ).ravel()

        coefficients = np.asarray(
            logistic.coef_
        ).ravel()

        feature_names = list(exp["features"])

        if len(coefficients) > len(feature_names):
            indicator = getattr(imputer, "indicator_", None)
            indices = getattr(indicator, "features_", [])

            feature_names.extend([
                f"{exp['features'][i]} (결측 지표)"
                for i in indices
            ])

        if (
            len(values) != len(coefficients)
            or len(feature_names) != len(coefficients)
        ):
            return None

        result = pd.DataFrame({
            "특징": [
                FEATURE_NAMES.get(name, name)
                for name in feature_names
            ],
            "로짓 기여도": np.round(
                values * coefficients, 3
            ),
        })

        ids = result["로짓 기여도"].abs().nlargest(8).index
        return result.loc[ids]

    except (KeyError, ValueError, TypeError, AttributeError):
        return None


# ============================================================
# 9. MPI 결과 상세 화면
# ============================================================

def show_mpi_report(exp, df, X, predictions, payload, video=None):
    page_title(
        "MPI 흥행 정량 평가",
        "개봉 전 멀티데이터 기반 영화 흥행 평가 및 BEP 예측",
    )

    selected_idx = st.selectbox(
        "분석 영화",
        options=list(range(len(predictions))),
        format_func=lambda idx: predictions.iloc[idx]["영화"],
        key="mpi_selected_movie",
    )

    selected = predictions.iloc[selected_idx]
    source = df.iloc[selected_idx]
    X_row = X.iloc[[selected_idx]]

    score = float(selected["MPI 점수"])

    left, right = st.columns([1, 1.15], gap="medium")

    # MPI 종합 평가
    with left:
        with st.container(border=True):
            st.markdown("#### MPI 종합 평가")

            render_html(
                mpi_gauge_html(score),
                height=215,
                scrolling=False,
            )

            details = ""
            details += html_row("BEP 예측", selected["BEP 예측"])
            details += html_row("분류 기준", "MPI 50점 이상: 달성")
            details += html_row("모델", exp["name"])

            details += (
                '<p class="tl-muted">'
                'MPI = BEP=1 모델 출력 × 100. '
                '실제 성공 확률로 보정되지 않은 점수입니다.'
                '</p>'
            )

            st.markdown(
                details,
                unsafe_allow_html=True,
            )

    # 영화 정보
    with right:
        valid_count = len(exp["features"]) - int(
            X_row.isna().sum(axis=1).iloc[0]
        )

        info = (
            f'<p class="tl-muted">'
            f'영화 코드: {safe(source.get("movie_code", "—"))}'
            f' · 관측 특징 {valid_count}/{len(exp["features"])}개'
            '</p>'
        )

        info += html_row("BEP 예측", selected["BEP 예측"])

        if video is not None:
            info += html_row(
                "영상 길이",
                f"{video['duration_sec']:.1f}초",
            )
            info += html_row(
                "분석 프레임",
                video["sampled_frames"],
            )
            info += html_row(
                "컷 탐지 수",
                video["cut_count"],
            )

        info += (
            '<p class="tl-muted">'
            '영상에서 확인하지 못한 영화 정보는 '
            '임의로 생성하지 않습니다.'
            '</p>'
        )

        show_card(
            str(selected["영화"]),
            info,
        )

    # 4개 영역
    st.markdown("### 분석 영역")

    columns = st.columns(4, gap="small")

    for column, (area_key, (title, items)) in zip(
        columns, AREAS.items()
    ):
        with column:
            content = ""
            count = 0

            for feature, label, unit in items:
                if feature in exp["features"]:
                    content += html_row(
                        label,
                        format_value(
                            source.get(feature, np.nan),
                            unit,
                        ),
                    )
                    count += 1

            if count == 0:
                content = (
                    '<p class="tl-muted">'
                    '선택 실험에 없는 분석 영역입니다.'
                    '</p>'
                )

            show_card(title, content, area_key)

    # 기여도와 유사 영화
    col1, col2 = st.columns([1, 1.2], gap="medium")

    factors = get_contributions(payload, X_row, exp)
    similar = find_similar_movies(exp, X_row)

    with col1:
        st.markdown("#### 주요 흥행 예측 요인")

        if factors is not None:
            st.dataframe(
                factors,
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "로짓 기여도는 모델 내부 설명값이며 "
                "인과관계를 뜻하지 않습니다."
            )
        else:
            st.info("특징 기여도를 계산할 수 없습니다.")

    with col2:
        st.markdown("#### 기존 영화와 비교")

        if similar is not None:
            st.dataframe(
                similar,
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "특징값이 가까운 기존 영화입니다. "
                "동일 장르 비교와는 다릅니다."
            )
        else:
            st.info("비교 가능한 특징값이 부족합니다.")

    # OUTPUT
    st.markdown("### OUTPUT · MPI 리포트")

    c1, c2, c3 = st.columns(3)

    c1.metric("종합 점수", f"{score:.1f} / 100")
    c2.metric("BEP 예측", selected["BEP 예측"])
    c3.metric(
        "관측 특징",
        f"{valid_count}/{len(exp['features'])}",
    )

    st.markdown("#### 영역별 세부 지표")

    area_details = []

    for area_key, (_, items) in AREAS.items():
        for feature, label, unit in items:
            if feature in exp["features"]:
                area_details.append({
                    "영역": area_key,
                    "세부 지표": label,
                    "값": format_value(
                        source.get(feature, np.nan),
                        unit,
                    ),
                })

    st.dataframe(
        pd.DataFrame(area_details),
        hide_index=True,
        width="stretch",
    )

    st.markdown("#### 동일 장르 과거작 대비 위치")
    st.info(
        "현재 학습 데이터에 동일 장르 비교용 컬럼이 "
        "명확하게 포함되지 않은 경우 순위를 계산하지 않습니다. "
        "위의 특징 유사 영화 비교표를 참고할 수 있습니다."
    )

    # JSON 리포트
    report = {
        "영화": str(selected["영화"]),
        "기준 실험": exp["name"],
        "MPI 점수": score,
        "BEP 예측": str(selected["BEP 예측"]),
        "영역별 세부 지표": area_details,
        "주요 기여 요인": (
            factors.to_dict("records")
            if factors is not None
            else []
        ),
        "유사 영화": (
            similar.to_dict("records")
            if similar is not None
            else []
        ),
        "동일 장르 과거작 대비 위치": "산출 불가",
    }

    st.download_button(
        "📥 MPI 리포트 JSON 다운로드",
        data=json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=str,
        ).encode("utf-8"),
        file_name="mpi_report.json",
        mime="application/json",
        key="mpi_report_download",
    )


# ============================================================
# 10. 학습 데이터 로딩
# ============================================================

try:
    experiments = [
        exp
        for exp in load_experiments()
        if (
            exp["source"].startswith("master_train_")
            and exp["source"].endswith(".xlsx")
        )
    ]

    if len(experiments) != 8:
        raise ValueError(
            f"학습 엑셀은 8개 필요합니다. "
            f"현재 {len(experiments)}개입니다."
        )

except Exception as error:
    st.error(f"학습 데이터 로딩 실패: {error}")
    st.stop()


EXP = {
    exp["key"]: exp
    for exp in experiments
}


def select_experiment(key, default=2):
    keys = list(EXP)

    selected = st.selectbox(
        "기준 실험",
        keys,
        index=min(default, len(keys) - 1),
        format_func=lambda x: (
            EXP[x]["name"].removeprefix("master_train_")
        ),
        key=key,
    )

    return EXP[selected]


# ============================================================
# 11. 사이드바
# ============================================================

st.sidebar.title("🎬 Trailer Lab")
st.sidebar.caption("영화 40편 · 8개 학습 실험")

MENU = [
    "프로젝트 개요",
    "분석 파이프라인",
    "데이터 관리",
    "모델 결과표",
    "종합 결과 해석",
    "신규 영화 시연",
    "MPI 흥행 평가",
]

menu = st.sidebar.radio(
    "메뉴",
    MENU,
    index=0,
)

st.sidebar.divider()
st.sidebar.caption(
    f"로지스틱 회귀 최적화 {SEARCH_COMBINATIONS}개 조합"
)

train_clicked = st.sidebar.button(
    "▶ 전체 실험 실행 / 모델 저장",
    type="primary",
    width="stretch",
)


# ============================================================
# 12. 전체 실험 실행
# ============================================================

if train_clicked:
    page_title(
        "전체 모델 학습 및 평가",
        "8개 데이터셋 × 외부 5-Fold 교차검증",
    )

    bar = st.progress(0, text="학습 준비 중")
    info = st.empty()
    logbox = st.empty()

    logs = []
    result_rows = []

    def on_progress(event):
        kind = event["type"]

        if kind == "experiment_start":
            info.info(
                f"{event['experiment']} · "
                f"특징 {event['n_features']}개"
            )

        elif kind == "fold_complete":
            bar.progress(
                float(event["progress"]),
                text=(
                    f"외부 Fold {event['completed_folds']}"
                    f"/{event['total_folds']} 완료"
                ),
            )

        elif kind == "model_saved":
            logs.append(
                f"✓ {event['experiment']} 모델 저장 완료"
            )

            logbox.code(
                "\n".join(logs),
                language="text",
            )

    try:
        OUT.mkdir(
            parents=True,
            exist_ok=True,
        )

        for index, exp in enumerate(experiments):
            on_progress({
                "type": "experiment_start",
                "experiment": exp["name"],
                "n_features": len(exp["features"]),
            })

            rows = evaluate_experiment(
                exp,
                progress_callback=on_progress,
                experiment_index=index,
                total_experiments=8,
            )

            result_rows.extend(rows)

            save_trained_model(
                exp,
                on_progress,
            )

        pd.DataFrame(result_rows).to_csv(
            OUT / "optimization_comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )

        st.cache_data.clear()
        bar.progress(1.0, text="모든 실험 완료")

        st.success("8개 실험 및 모델 저장 완료")

        st.dataframe(
            pd.DataFrame(result_rows),
            hide_index=True,
            width="stretch",
        )

    except Exception as error:
        st.error(f"모델 학습 오류: {error}")

    st.stop()


# ============================================================
# 13. 분석 결과 로딩
# ============================================================

comparison = get_result(
    "optimization_comparison.csv"
)


# ============================================================
# 14. 프로젝트 개요
# ============================================================

if menu == "프로젝트 개요":
    page_title(
        "🎬 Trailer Lab",
        "영화 예고편 기반 흥행 예측 및 MPI 분석 시스템",
    )

    st.write(
        "기존 영화 40편의 데이터를 8개 특징 조합으로 "
        "분석하고, 신규 MP4 예고편에서 영상 특징을 "
        "추출하여 MPI를 계산하는 시스템입니다."
    )

    overview = pd.DataFrame([
        {
            "실험": exp["name"],
            "영화 수": len(exp["X"]),
            "특징 수": len(exp["features"]),
            "원본 null": int(
                exp["X"].isna().sum().sum()
            ),
            "저장 모델": (
                "있음"
                if (
                    MODEL_DIR
                    / f"{exp['key']}_model.joblib"
                ).exists()
                else "없음"
            ),
        }
        for exp in experiments
    ])

    st.dataframe(
        overview,
        hide_index=True,
        width="stretch",
    )

    st.info(
        "신규 영화 예측은 학습된 모델을 불러와서 "
        "수행하며, 예측할 때 다시 학습하지 않습니다."
    )


# ============================================================
# 15. 분석 파이프라인
# ============================================================

elif menu == "분석 파이프라인":
    page_title(
        "분석 파이프라인",
        "데이터 수집부터 MPI 흥행 평가까지",
    )

    st.markdown(
        """
### 전체 과정

1. 기존 영화 40편의 8개 실험 데이터 불러오기
2. L2·L1·최적화 로지스틱 회귀 비교
3. 외부 5-Fold 및 내부 3-Fold 검증
4. 최적화 모델 저장
5. 신규 MP4 예고편 업로드
6. 컷 전환·어두운 프레임·텍스트 면적 추출
7. 배우·감독·개봉·온라인 반응 특징 결합
8. 저장된 모델을 사용한 BEP 및 MPI 예측
9. 영역별 세부 지표와 최종 리포트 생성
        """
    )

    st.warning(
        "MP4만으로 WHO, WHEN, ONLINE의 모든 특징을 "
        "자동 추출할 수 없습니다. "
        "추가 데이터나 수동 입력이 필요합니다."
    )


# ============================================================
# 16. 데이터 관리
# ============================================================

elif menu == "데이터 관리":
    page_title(
        "데이터 관리",
        "학습용 데이터 및 결측 현황",
    )

    exp = select_experiment("data_exp")

    c1, c2, c3 = st.columns(3)

    c1.metric("영화 수", len(exp["X"]))
    c2.metric("특징 수", len(exp["features"]))
    c3.metric(
        "결측값 수",
        int(exp["X"].isna().sum().sum()),
    )

    tab1, tab2 = st.tabs([
        "학습 데이터",
        "결측 현황",
    ])

    with tab1:
        st.dataframe(
            exp["df"].fillna("null"),
            hide_index=True,
            width="stretch",
        )

    with tab2:
        missing = pd.DataFrame({
            "특징": exp["features"],
            "결측값 수": exp["X"].isna().sum().values,
            "결측률 (%)": (
                exp["X"].isna().mean().values * 100
            ).round(1),
        })

        st.dataframe(
            missing,
            hide_index=True,
            width="stretch",
        )

        st.bar_chart(
            missing.set_index("특징")["결측률 (%)"]
        )


# ============================================================
# 17. 모델 결과표
# ============================================================

elif menu == "모델 결과표":
    page_title(
        "모델 결과표",
        "8개 데이터셋 × 3개 로지스틱 회귀 모델",
    )

    if comparison is None:
        st.warning(
            "전체 실험을 먼저 실행하세요."
        )

    else:
        st.markdown("### 정확도 점수 (%)")

        pivot = (
            comparison.pivot(
                index="experiment",
                columns="model",
                values="accuracy",
            )
            .reindex(columns=list(MODEL_LABELS))
            .rename(columns=MODEL_LABELS)
        )

        st.dataframe(
            (pivot * 100).round(1),
            width="stretch",
        )

        st.bar_chart(pivot * 100)

        st.markdown("### 세부 성능 지표")

        st.dataframe(
            comparison,
            hide_index=True,
            width="stretch",
        )

        download_csv(
            comparison,
            "optimization_comparison.csv",
            "comparison_download",
        )


# ============================================================
# 18. 종합 결과 해석
# ============================================================

elif menu == "종합 결과 해석":
    page_title(
        "종합 결과 해석",
        "기존 영화 40편의 교차검증 결과",
    )

    exp = select_experiment(
        "interpret_exp"
    )

    if comparison is not None:
        rows = comparison[
            comparison["experiment"] == exp["name"]
        ]

        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
        )

    predictions = get_result(
        f"{exp['key']}_predictions.csv"
    )

    if predictions is not None:
        st.markdown("### 영화별 검증 결과")

        st.dataframe(
            predictions,
            hide_index=True,
            width="stretch",
        )

        download_csv(
            predictions,
            "oof_predictions.csv",
            "oof_download",
        )

    settings = get_result(
        f"{exp['key']}_settings.csv"
    )

    if settings is not None:
        with st.expander("Fold별 최적 설정"):
            st.dataframe(
                settings,
                hide_index=True,
                width="stretch",
            )


# ============================================================
# 19. 신규 영화 시연
# ============================================================

elif menu == "신규 영화 시연":
    page_title(
        "신규 영화 시연",
        "MP4 예고편 업로드 · 영상 특징 추출 · BEP 예측",
    )

    mode = st.radio(
        "분석 방식",
        [
            "MP4 예고편 분석",
            "전처리 엑셀/CSV 분석",
        ],
        horizontal=True,
    )

    exp = select_experiment(
        "new_exp",
        default=2,
    )

    st.caption(
        f"기준 실험: {exp['name']} · "
        f"특징 {len(exp['features'])}개"
    )

    video_file = None
    extra_df = None
    manual = {}
    use_ocr = False
    allow_missing = False
    title = ""

    # --------------------------------------------------------
    # MP4 입력
    # --------------------------------------------------------

    if mode == "MP4 예고편 분석":
        video_file = st.file_uploader(
            "MP4 예고편 업로드",
            type=["mp4"],
            key="movie_video",
        )

        if video_file is not None:
            st.video(video_file)

            title = st.text_input(
                "영화 제목",
                value=Path(video_file.name).stem,
            )
        else:
            title = st.text_input(
                "영화 제목",
            )

        extra_file = st.file_uploader(
            "추가 특징 데이터 (선택)",
            type=["xlsx", "csv"],
            key="extra_data",
        )

        if extra_file is not None:
            try:
                extra_df = read_uploaded_table(
                    extra_file
                )

                st.dataframe(
                    extra_df.fillna("null"),
                    hide_index=True,
                    width="stretch",
                )

            except Exception as error:
                st.error(f"추가 파일 오류: {error}")

        use_ocr = st.checkbox(
            "OCR로 화면 텍스트 면적 분석",
            value=True,
        )

        with st.expander(
            "추가 특징값 수동 입력",
            expanded=extra_df is None,
        ):
            for feature in exp["features"]:
                if feature not in VIDEO_FEATURES:
                    manual[feature] = st.number_input(
                        FEATURE_NAMES.get(feature, feature),
                        value=None,
                        placeholder="미입력(null)",
                        format="%.6f",
                        key=f"manual_{feature}",
                    )

        allow_missing = st.checkbox(
            "부족한 특징을 null로 처리하여 예측 (실험용)",
            value=False,
        )

        ready = (
            video_file is not None
            and bool(title.strip())
        )

    # --------------------------------------------------------
    # 전처리 데이터 입력
    # --------------------------------------------------------

    else:
        data_file = st.file_uploader(
            "전처리 엑셀 또는 CSV 업로드",
            type=["xlsx", "csv"],
            key="new_data",
        )

        if data_file is not None:
            try:
                extra_df = read_uploaded_table(
                    data_file
                )

                st.dataframe(
                    extra_df.fillna("null"),
                    hide_index=True,
                    width="stretch",
                )

            except Exception as error:
                st.error(f"파일 읽기 실패: {error}")

        ready = extra_df is not None

    # --------------------------------------------------------
    # 입력 양식
    # --------------------------------------------------------

    with st.expander("신규 영화 입력 양식"):
        template = pd.DataFrame([{
            "movie_title": "신규 영화",
            **{
                feature: np.nan
                for feature in exp["features"]
            },
        }])

        download_csv(
            template,
            "new_movie_template.csv",
            "template_download",
        )

    # --------------------------------------------------------
    # 분석 버튼
    # --------------------------------------------------------

    clicked = st.button(
        "▶ 신규 영화 분석 시작",
        type="primary",
        width="stretch",
        disabled=not ready,
    )

    if clicked:
        progress = st.progress(
            0,
            text="분석 준비 중",
        )

        status_box = st.empty()
        messages = []

        def update_progress(value, message):
            progress.progress(
                float(np.clip(value, 0, 1)),
                text=message,
            )

            if not messages or messages[-1] != message:
                messages.append(message)

                status_box.code(
                    "\n".join(messages[-8:]),
                    language="text",
                )

        try:
            video_summary = None

            # MP4 영상 분석
            if mode == "MP4 예고편 분석":
                update_progress(
                    0.02,
                    "MP4 파일 저장 중",
                )

                with NamedTemporaryFile(
                    suffix=".mp4",
                    delete=False,
                ) as temp:
                    temp_path = Path(temp.name)
                    video_file.seek(0)

                    while True:
                        chunk = video_file.read(1024 * 1024)

                        if not chunk:
                            break

                        temp.write(chunk)

                try:
                    video_summary = analyze_trailer(
                        temp_path,
                        progress=lambda p, msg: update_progress(
                            0.08 + 0.70 * p,
                            msg,
                        ),
                        use_ocr=use_ocr,
                    )

                finally:
                    temp_path.unlink(
                        missing_ok=True
                    )

                update_progress(
                    0.82,
                    "영상 특징 추출 및 추가 데이터 결합",
                )

                if extra_df is not None:
                    df = (
                        extra_df.dropna(how="all")
                        .reset_index(drop=True)
                        .copy()
                    )

                    if len(df) != 1:
                        raise ValueError(
                            "MP4 1개와 결합할 추가 데이터는 "
                            "영화 1행이어야 합니다."
                        )

                else:
                    df = pd.DataFrame([{
                        "movie_title": title,
                    }])

                df.loc[0, "movie_title"] = title.strip()

                for feature, value in manual.items():
                    if (
                        feature not in df.columns
                        or pd.isna(df.loc[0, feature])
                    ):
                        df.loc[0, feature] = value

                # 영상 특징 우선 반영
                for feature in VIDEO_FEATURES:
                    if feature in exp["features"]:
                        df.loc[0, feature] = video_summary[
                            feature
                        ]

                # 없는 컬럼은 null로 유지
                for feature in exp["features"]:
                    if feature not in df.columns:
                        df[feature] = np.nan

                missing = [
                    feature
                    for feature in exp["features"]
                    if pd.isna(df.loc[0, feature])
                ]

                if missing and not allow_missing:
                    raise ValueError(
                        "미입력 특징: "
                        + ", ".join(missing)
                        + "\n추가 데이터를 입력하거나 "
                        "결측 처리 옵션을 선택하세요."
                    )

            else:
                df = extra_df

            # 특징 검증
            update_progress(
                0.87,
                "입력 특징 검증 중",
            )

            df, titles, X = prepare_new_data(
                df,
                exp,
            )

            # 모델 로딩
            update_progress(
                0.92,
                "저장된 모델 불러오는 중",
            )

            payload = load_trained_model(
                exp
            )

            if payload["features"] != list(exp["features"]):
                raise ValueError(
                    "저장 모델과 입력 특징 구성이 다릅니다."
                )

            # 예측
            update_progress(
                0.96,
                "BEP 및 MPI 계산 중",
            )

            probabilities = (
                payload["model"]
                .predict_proba(
                    X[payload["features"]]
                )[:, 1]
            )

            predictions = pd.DataFrame({
                "영화": titles.to_numpy(),
                "MPI 점수": np.round(
                    probabilities * 100,
                    1,
                ),
                "BEP 예측": np.where(
                    probabilities >= 0.5,
                    "달성",
                    "미달",
                ),
                "미입력 특징 수": (
                    X.isna().sum(axis=1).values
                ),
            })

            # 세션 저장
            st.session_state["mpi_analysis"] = {
                "exp": exp["key"],
                "df": df,
                "X": X,
                "predictions": predictions,
                "payload": payload,
                "video": video_summary,
                "mode": mode,
            }

            update_progress(
                1.0,
                "분석 완료",
            )

            st.success(
                "신규 영화 분석 완료! "
                "사이드바의 MPI 흥행 평가에서 "
                "상세 리포트를 확인하세요."
            )

        except Exception as error:
            st.error(f"분석 실패: {error}")

    # 분석 결과 요약
    saved = st.session_state.get(
        "mpi_analysis"
    )

    if saved is not None:
        st.markdown("### 최근 분석 결과")

        st.dataframe(
            saved["predictions"],
            hide_index=True,
            width="stretch",
        )

        download_csv(
            saved["predictions"],
            "mpi_predictions.csv",
            "new_result_download",
        )

        if saved["video"] is not None:
            st.markdown("### 영상 특징 분석 결과")

            video_table = pd.DataFrame([
                saved["video"]
            ]).T

            video_table.columns = ["측정값"]

            st.dataframe(
                video_table,
                width="stretch",
            )

        st.info(
            "최종 MPI 점수와 영역별 분석은 "
            "'MPI 흥행 평가' 메뉴에서 확인하세요."
        )


# ============================================================
# 20. MPI 흥행 평가 - 별도 메뉴
# ============================================================

elif menu == "MPI 흥행 평가":
    saved = st.session_state.get(
        "mpi_analysis"
    )

    if saved is None:
        page_title(
            "MPI 흥행 평가",
            "신규 영화의 종합 흥행 평가 리포트",
        )

        st.info(
            "아직 분석된 영화가 없습니다. "
            "'신규 영화 시연' 메뉴에서 "
            "MP4 또는 전처리 데이터를 먼저 분석하세요."
        )

        st.stop()

    exp = EXP.get(saved["exp"])

    if exp is None:
        st.error(
            "기준 실험을 찾을 수 없습니다. "
            "신규 영화를 다시 분석하세요."
        )
        st.stop()

    show_mpi_report(
        exp=exp,
        df=saved["df"],
        X=saved["X"],
        predictions=saved["predictions"],
        payload=saved["payload"],
        video=saved["video"],
    )

    st.markdown("### 전체 예측 결과")

    st.dataframe(
        saved["predictions"],
        hide_index=True,
        width="stretch",
    )

    download_csv(
        saved["predictions"],
        "mpi_result.csv",
        "mpi_result_download",
    )
