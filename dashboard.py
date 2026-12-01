
"""
Trailer Lab
영화 예고편 MP4 분석 및 MPI 흥행 평가 대시보드

메뉴 구성
1. 프로젝트 개요
2. 분석 파이프라인
3. 데이터 관리
4. 모델 결과표
5. 종합 결과 해석
6. 신규 영화 시연
7. MPI 흥행 평가

필요 파일
- dashboard.py
- logistic_analysis.py
- optimize_models.py
- trailer_analyzer.py
- master_train_01~08.xlsx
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
# 1. Streamlit 기본 설정
# ============================================================

st.set_page_config(
    page_title="Trailer Lab | MPI 흥행 평가",
    page_icon="🎬",
    layout="wide",
)

st.markdown(
    """
<style>
.stApp {
    background: #15171d;
    color: #edf2fc;
}

[data-testid="stSidebar"] {
    background: #20242e;
    border-right: 1px solid #313846;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stMetric"] {
    background: #20242e;
    border: 1px solid #343d4d;
    padding: 14px;
    border-radius: 12px;
}

.t-title {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -.04em;
    color: #f5f7ff;
}

.t-sub {
    color: #a8b3c7;
    font-size: .9rem;
    margin-bottom: 14px;
}

.t-card {
    border: 1px solid #353d4b;
    border-radius: 13px;
    background: #1e222a;
    padding: 16px;
    margin-bottom: 12px;
}

.t-card h3 {
    margin: 0 0 12px;
    font-size: 1.05rem;
    color: #f1f5ff;
    font-weight: 750;
}

.t-tag {
    float: right;
    color: #a9bdff;
    font-size: .76rem;
}

.t-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 6px 0;
    border-bottom: 1px solid #333b48;
    font-size: .84rem;
}

.t-row span:first-child {
    color: #b5c1d6;
}

.t-row span:last-child {
    font-weight: 650;
    text-align: right;
    color: #f1f5ff;
}

.t-muted {
    font-size: .8rem;
    color: #9aa8c0;
}

.t-section {
    font-size: 1.12rem;
    font-weight: 800;
    margin: 18px 0 10px;
}

.t-result {
    padding: 14px;
    border: 1px solid #353d4b;
    border-radius: 12px;
    background: #20242e;
    margin-bottom: 12px;
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# 2. 모델 설정
# ============================================================

LABELS = {
    "baseline": "기존 L2 모델",
    "l1": "L1 정규화 모델",
    "optimized": "최적화 모델",
}

AREA = {
    "WHO": (
        "배우 및 감독",
        [
            (
                "collab_bep_profit_estimate_eok",
                "배우·감독 협업 BEP 추정 성과",
                "억 원",
            ),
            (
                "director_mean_past_gross_eok",
                "감독 과거 평균 매출",
                "억 원",
            ),
            (
                "top3_actor_past_gross_eok",
                "주연 3인 과거 매출",
                "억 원",
            ),
            (
                "actor_tenure_mean",
                "배우 평균 경력",
                "년",
            ),
            (
                "actor_director_collab_mean",
                "배우·감독 평균 협업",
                "회",
            ),
            (
                "actor_action_count_sum",
                "주연 액션 출연 합계",
                "회",
            ),
            (
                "actor_romance_count_sum",
                "주연 로맨스 출연 합계",
                "회",
            ),
        ],
    ),

    "WHEN": (
        "개봉 시점 및 시장",
        [
            (
                "winter_release",
                "겨울 개봉",
                "bool",
            ),
            (
                "prior_genre_bep_achievement_ratio",
                "전년도 동일 장르 BEP 달성 비율",
                "ratio",
            ),
        ],
    ),

    "WHAT": (
        "예고편 영상",
        [
            (
                "cuts_per_minute",
                "분당 컷 전환",
                "회/분",
            ),
            (
                "dark_frame_ratio_pct",
                "어두운 프레임 비율",
                "%",
            ),
            (
                "mean_text_area_ratio_pct",
                "평균 텍스트 면적 비율",
                "%",
            ),
        ],
    ),

    "ONLINE": (
        "온라인 반응",
        [
            (
                "comment_positive_ratio",
                "긍정 댓글 비율",
                "ratio",
            ),
            (
                "comment_negative_ratio",
                "부정 댓글 비율",
                "ratio",
            ),
            (
                "search_trend_change",
                "검색 관심도 변화",
                "",
            ),
            (
                "search_peak_day",
                "검색 관심도 최고점",
                "일",
            ),
        ],
    ),
}

VIDEO_FEATURES = [
    "cuts_per_minute",
    "dark_frame_ratio_pct",
    "mean_text_area_ratio_pct",
]

FEATURE_NAMES = {
    feature: label
    for _, (_, items) in AREA.items()
    for feature, label, _ in items
}


# ============================================================
# 3. 공통 UI 함수
# ============================================================

def safe_html(value):
    return escape(
        str(value),
        quote=True,
    )


def format_value(value, unit=""):

    if pd.isna(value):
        return "—"

    if unit == "bool":
        return (
            "예"
            if float(value) >= 0.5
            else "아니오"
        )

    if unit == "ratio":
        return f"{float(value) * 100:.1f}%"

    if isinstance(
        value,
        (int, float, np.number),
    ):
        return f"{float(value):,.2f}{unit}"

    return str(value)


def render_row(label, value):

    return (
        '<div class="t-row">'
        f"<span>{safe_html(label)}</span>"
        f"<span>{safe_html(value)}</span>"
        "</div>"
    )


def render_card(title, content, tag=""):

    st.markdown(
        (
            '<div class="t-card">'
            f"<h3>{safe_html(title)}"
            f'<span class="t-tag">'
            f"{safe_html(tag)}"
            "</span></h3>"
            f"{content}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_header(title, subtitle=""):

    st.markdown(
        (
            f'<div class="t-title">'
            f"{safe_html(title)}</div>"
            f'<div class="t-sub">'
            f"{safe_html(subtitle)}</div>"
        ),
        unsafe_allow_html=True,
    )


# ============================================================
# 4. MPI 반원형 게이지
# ============================================================

def gauge(score):

    score = float(
        np.clip(
            score,
            0,
            100,
        )
    )

    length = 251.3 * score / 100

    # SVG는 st.markdown으로 출력하지 않고
    # 별도의 HTML 컴포넌트에서 렌더링한다.

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">

<style>
html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: transparent;
    overflow: hidden;
}}

.gauge-container {{
    width: 100%;
    height: 195px;
    display: flex;
    align-items: center;
    justify-content: center;
}}

svg {{
    width: 100%;
    max-width: 340px;
    height: 190px;
    display: block;
}}
</style>

</head>
<body>

<div class="gauge-container">
<svg viewBox="0 0 320 190">

    <path
        d="M35 150 A125 125 0 0 1 285 150"
        stroke="#384252"
        fill="none"
        stroke-width="17"
    />

    <path
        d="M35 150 A125 125 0 0 1 285 150"
        stroke="#95b0ff"
        fill="none"
        stroke-width="17"
        stroke-linecap="round"
        stroke-dasharray="{length:.2f} 400"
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

    <text
        x="30"
        y="180"
        fill="#9dabbd"
        font-size="12"
    >0</text>

    <text
        x="283"
        y="180"
        fill="#9dabbd"
        font-size="12"
    >100</text>

</svg>
</div>

</body>
</html>
"""


# ============================================================
# 5. 업로드 파일 읽기
# ============================================================

def read_table(file):

    data = file.getvalue()

    if file.name.lower().endswith(".csv"):

        try:
            return pd.read_csv(
                BytesIO(data),
                encoding="utf-8-sig",
                na_values=["null", "NULL", ""],
                dtype={
                    "movie_code": "string",
                },
            )

        except UnicodeDecodeError:

            return pd.read_csv(
                BytesIO(data),
                encoding="cp949",
                na_values=["null", "NULL", ""],
                dtype={
                    "movie_code": "string",
                },
            )

    excel = pd.ExcelFile(
        BytesIO(data)
    )

    sheet = (
        "학습데이터"
        if "학습데이터" in excel.sheet_names
        else excel.sheet_names[0]
    )

    return pd.read_excel(
        excel,
        sheet_name=sheet,
        na_values=["null", "NULL", ""],
        dtype={
            "movie_code": "string",
        },
    )


def prepare_table(raw, exp):

    df = (
        raw.dropna(how="all")
        .reset_index(drop=True)
        .copy()
    )

    df.columns = (
        df.columns.astype(str).str.strip()
    )

    if df.empty or "movie_title" not in df:
        raise ValueError(
            "movie_title 컬럼이 필요합니다."
        )

    if df.columns.duplicated().any():
        raise ValueError(
            "중복된 컬럼이 있습니다."
        )

    missing = [
        feature
        for feature in exp["features"]
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            "필요한 특징 컬럼이 없습니다: "
            + ", ".join(missing)
        )

    titles = (
        df["movie_title"]
        .astype("string")
        .str.strip()
    )

    if (
        titles.isna().any()
        or titles.eq("").any()
        or titles.duplicated().any()
    ):
        raise ValueError(
            "영화 제목이 비었거나 중복됩니다."
        )

    known = set(
        exp["df"]["movie_title"]
        .astype(str)
        .str.strip()
    )

    overlap = (
        set(titles.astype(str))
        & known
    )

    if overlap:
        raise ValueError(
            "학습에 포함된 영화는 신규 영화로 "
            "예측할 수 없습니다: "
            + ", ".join(sorted(overlap))
        )

    X = df[
        exp["features"]
    ].copy()

    for feature in X:

        if str(X[feature].dtype) in (
            "object",
            "string",
        ):
            X[feature] = (
                X[feature]
                .astype("string")
                .str.replace(
                    ",",
                    "",
                    regex=False,
                )
            )

        X[feature] = pd.to_numeric(
            X[feature],
            errors="raise",
        )

    if np.isinf(
        X.to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "무한대 특징값이 있습니다."
        )

    if X.isna().all(axis=1).any():
        raise ValueError(
            "모든 특징이 null인 영화가 있습니다."
        )

    return df, titles, X


# ============================================================
# 6. 기존 결과 CSV 읽기
# ============================================================

@st.cache_data(show_spinner=False)
def cached_csv(path, mtime):

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
    )


def result_file(name):

    path = OUT / name

    if path.is_file():

        return cached_csv(
            str(path),
            path.stat().st_mtime_ns,
        )

    return None


def download(df, name, key):

    st.download_button(
        "📥 CSV 다운로드",
        df.to_csv(
            index=False,
            na_rep="null",
        ).encode("utf-8-sig"),
        file_name=name,
        mime="text/csv",
        key=key,
    )


# ============================================================
# 7. 기존 영화 비교
# ============================================================

def similar_movies(exp, rowx, n=5):

    train = exp["X"]
    source = rowx.iloc[0]

    features = [
        feature
        for feature in exp["features"]
        if (
            pd.notna(source[feature])
            and train[feature].notna().sum() >= 3
        )
    ]

    if not features:
        return None

    median = train[
        features
    ].median()

    std = (
        train[features]
        .std()
        .replace(0, np.nan)
        .fillna(1)
    )

    distances = np.sqrt(
        (
            (
                (
                    train[features].fillna(median)
                    - source[features]
                )
                / std
            ) ** 2
        ).mean(axis=1)
    )

    ids = distances.nsmallest(n).index

    return pd.DataFrame({
        "비교 영화": (
            exp["df"]
            .loc[ids, "movie_title"]
            .values
        ),
        "실제 BEP": np.where(
            exp["y"].loc[ids].values == 1,
            "달성",
            "미달",
        ),
        "특징 거리": (
            distances
            .loc[ids]
            .round(2)
            .values
        ),
    })


# ============================================================
# 8. 로지스틱 회귀 기여도
# ============================================================

def coefficients(payload, X, exp):

    try:

        model = payload["model"]

        imputer = model.named_steps[
            "imputer"
        ]

        scaler = model.named_steps[
            "scaler"
        ]

        logistic = model.named_steps[
            "logistic"
        ]

        transformed = imputer.transform(
            X[exp["features"]]
        )

        values = np.asarray(
            scaler.transform(
                transformed
            )
        ).ravel()

        beta = np.asarray(
            logistic.coef_
        ).ravel()

        names = list(
            exp["features"]
        )

        if len(beta) > len(names):

            indicator = getattr(
                imputer,
                "indicator_",
                None,
            )

            indices = getattr(
                indicator,
                "features_",
                [],
            )

            names += [
                (
                    f"{exp['features'][i]}"
                    " (결측 지표)"
                )
                for i in indices
            ]

        if (
            len(names) != len(beta)
            or len(values) != len(beta)
        ):
            return None

        result = pd.DataFrame({
            "특징": [
                FEATURE_NAMES.get(
                    feature,
                    feature,
                )
                for feature in names
            ],
            "로짓 기여도": np.round(
                values * beta,
                3,
            ),
        })

        ids = (
            result["로짓 기여도"]
            .abs()
            .nlargest(8)
            .index
        )

        return result.loc[ids]

    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return None


# ============================================================
# 9. MPI 흥행 평가 리포트
# ============================================================

def render_mpi_report(
    exp,
    df,
    X,
    output,
    payload,
    video_summary=None,
):

    render_header(
        "MPI 흥행 정량 평가",
        "개봉 전 특징 기반 BEP 달성 모델 평가",
    )

    # --------------------------------------------------------
    # 분석 영화 선택
    # --------------------------------------------------------

    index = st.selectbox(
        "분석 영화",
        options=list(range(len(output))),
        format_func=lambda i: str(
            output.iloc[i]["영화"]
        ),
        key="mpi_movie_select",
    )

    selected = output.iloc[index]
    source = df.iloc[index]
    rowx = X.iloc[[index]]

    score = float(
        selected["MPI 점수"]
    )

    left, right = st.columns(
        [1, 1.15],
        gap="medium",
    )

    # --------------------------------------------------------
    # MPI 종합 평가
    # --------------------------------------------------------

    with left:

        with st.container(border=True):

            st.markdown(
                "#### MPI 종합 평가"
            )

            # SVG 렌더링 오류 해결
            render_html(
                gauge(score),
                height=205,
                scrolling=False,
            )

            info = ""

            info += render_row(
                "BEP 예측",
                selected["BEP 예측"],
            )

            info += render_row(
                "분류 기준",
                "MPI 50점 이상: 달성",
            )

            info += render_row(
                "기준 모델",
                exp["name"],
            )

            info += (
                '<p class="t-muted">'
                "MPI = 모델의 BEP=1 출력 × 100"
                " · 미보정 점수"
                "</p>"
            )

            st.markdown(
                info,
                unsafe_allow_html=True,
            )

    # --------------------------------------------------------
    # 영화 기본 정보
    # --------------------------------------------------------

    with right:

        code = source.get(
            "movie_code",
            "—",
        )

        valid_count = (
            len(exp["features"])
            - int(
                rowx.isna()
                .sum(axis=1)
                .iloc[0]
            )
        )

        content = (
            '<p class="t-muted">'
            f"영화코드 {safe_html(code)} · "
            f"관측 특징 {valid_count}/"
            f"{len(exp['features'])}개"
            "</p>"
        )

        content += render_row(
            "BEP 예측",
            selected["BEP 예측"],
        )

        if video_summary is not None:

            content += render_row(
                "영상 길이",
                (
                    f"{video_summary['duration_sec']:.1f}초"
                ),
            )

            content += render_row(
                "분석 프레임",
                video_summary["sampled_frames"],
            )

            content += render_row(
                "컷 탐지 수",
                video_summary["cut_count"],
            )

        content += (
            '<p class="t-muted">'
            "영상으로 확인할 수 없는 "
            "정보는 임의로 생성하지 않습니다."
            "</p>"
        )

        render_card(
            str(selected["영화"]),
            content,
        )

    # --------------------------------------------------------
    # WHO / WHEN / WHAT / ONLINE
    # --------------------------------------------------------

    st.markdown(
        "### 분석 영역"
    )

    columns = st.columns(
        4,
        gap="small",
    )

    for col, (
        area_key,
        (title, items),
    ) in zip(
        columns,
        AREA.items(),
    ):

        with col:

            content = ""
            count = 0

            for (
                feature,
                label,
                unit,
            ) in items:

                if feature in exp["features"]:

                    content += render_row(
                        label,
                        format_value(
                            source.get(
                                feature,
                                np.nan,
                            ),
                            unit,
                        ),
                    )

                    count += 1

            if count == 0:
                content = (
                    '<p class="t-muted">'
                    "선택 실험에 포함되지 않은 영역"
                    "</p>"
                )

            render_card(
                title,
                content,
                area_key,
            )

    # --------------------------------------------------------
    # 주요 흥행 예측 요인 / 기존 영화 비교
    # --------------------------------------------------------

    col1, col2 = st.columns(
        [1, 1.2],
        gap="medium",
    )

    factor = coefficients(
        payload,
        rowx,
        exp,
    )

    neighbors = similar_movies(
        exp,
        rowx,
    )

    with col1:

        st.markdown(
            "#### 주요 흥행 예측 요인"
        )

        if factor is not None:

            st.dataframe(
                factor,
                hide_index=True,
                width="stretch",
            )

            st.caption(
                "전처리 후 특징값 × 회귀계수. "
                "모델의 내부 설명값이며 "
                "인과관계를 의미하지 않습니다."
            )

        else:

            st.info(
                "선택 모델의 특징 기여도를 "
                "계산할 수 없습니다."
            )

    with col2:

        st.markdown(
            "#### 기존 영화와 비교"
        )

        if neighbors is not None:

            st.dataframe(
                neighbors,
                hide_index=True,
                width="stretch",
            )

            st.caption(
                "모델 입력 특징이 가까운 영화입니다. "
                "장르를 확인하지 못했다면 "
                "동일 장르 비교로 해석하지 않습니다."
            )

        else:

            st.info(
                "비교할 공통 특징값이 부족합니다."
            )

    # --------------------------------------------------------
    # OUTPUT / MPI 리포트
    # --------------------------------------------------------

    st.markdown(
        "### OUTPUT · MPI 리포트"
    )

    a, b, c = st.columns(3)

    a.metric(
        "종합 점수",
        f"{score:.1f}/100",
    )

    b.metric(
        "BEP 예측",
        selected["BEP 예측"],
    )

    c.metric(
        "관측 특징",
        f"{valid_count}/{len(exp['features'])}",
    )

    st.markdown(
        "#### 영역별 세부 지표"
    )

    details = []

    for area_key, (_, items) in AREA.items():

        for (
            feature,
            label,
            unit,
        ) in items:

            if feature in exp["features"]:

                details.append({
                    "영역": area_key,
                    "세부 지표": label,
                    "값": format_value(
                        source.get(
                            feature,
                            np.nan,
                        ),
                        unit,
                    ),
                })

    st.dataframe(
        pd.DataFrame(details),
        hide_index=True,
        width="stretch",
    )

    st.markdown(
        "#### 동일 장르 과거작 대비 위치"
    )

    st.info(
        "현재 입력 데이터에 비교 가능한 "
        "장르 정보와 기준이 없다면 동일 장르 "
        "순위는 계산하지 않습니다. "
        "대신 위의 특징 유사 영화 비교를 "
        "참조할 수 있습니다."
    )

    # --------------------------------------------------------
    # 최종 리포트 JSON
    # --------------------------------------------------------

    record = {
        "영화": str(
            selected["영화"]
        ),
        "실험": exp["name"],
        "MPI 점수": score,
        "BEP 예측": str(
            selected["BEP 예측"]
        ),
        "영역별 세부 지표": details,
        "유사 영화": (
            neighbors.to_dict("records")
            if neighbors is not None
            else []
        ),
        "주요 기여 요인": (
            factor.to_dict("records")
            if factor is not None
            else []
        ),
        "MPI 정의": (
            "모델의 BEP=1 출력 × 100"
        ),
    }

    st.download_button(
        "📥 MPI 리포트 JSON 다운로드",
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
            default=str,
        ).encode("utf-8"),
        file_name="mpi_report.json",
        mime="application/json",
    )


# ============================================================
# 10. 기존 학습 데이터 로딩
# ============================================================

try:

    experiments = [
        exp
        for exp in load_experiments()
        if (
            exp["source"].startswith(
                "master_train_"
            )
            and exp["source"].endswith(
                ".xlsx"
            )
        )
    ]

    if len(experiments) != 8:
        raise ValueError(
            "학습 엑셀 8개가 필요합니다. "
            f"현재 {len(experiments)}개입니다."
        )

except Exception as error:

    st.error(
        f"학습 데이터 로딩 오류: {error}"
    )

    st.stop()


EXP = {
    exp["key"]: exp
    for exp in experiments
}


def choose_experiment(key, default=2):

    keys = list(EXP)

    selected = st.selectbox(
        "기준 실험",
        keys,
        index=min(
            default,
            len(keys) - 1,
        ),
        format_func=lambda x: (
            EXP[x]["name"]
            .removeprefix("master_train_")
        ),
        key=key,
    )

    return EXP[selected]


# ============================================================
# 11. 사이드바
# ============================================================

st.sidebar.title(
    "🎬 Trailer Lab"
)

st.sidebar.caption(
    "영화 40편 · 8개 학습 실험"
)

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
    index=5,
)

st.sidebar.divider()

st.sidebar.caption(
    f"로지스틱 회귀 최적화 "
    f"{SEARCH_COMBINATIONS}개 조합"
)

train_clicked = st.sidebar.button(
    "▶ 전체 실험 실행 / 모델 저장",
    type="primary",
    width="stretch",
)


# ============================================================
# 12. 기존 8개 실험 실행
# ============================================================

if train_clicked:

    st.header(
        "8개 데이터셋 검증 및 모델 저장"
    )

    progress = st.progress(
        0,
        text="실험 준비 중",
    )

    info = st.empty()
    log_view = st.empty()

    logs = []
    result_rows = []

    def on_progress(event):

        event_type = event["type"]

        if event_type == "experiment_start":

            info.info(
                f"{event['experiment']} · "
                f"{event['n_features']}개 특징 검증 중"
            )

        elif event_type == "fold_complete":

            progress.progress(
                float(event["progress"]),
                text=(
                    "외부 Fold "
                    f"{event['completed_folds']}/"
                    f"{event['total_folds']} 완료"
                ),
            )

        elif event_type == "model_saved":

            logs.append(
                f"✓ {event['experiment']} 모델 저장"
            )

            log_view.code(
                "\n".join(logs),
                language="text",
            )

    try:

        OUT.mkdir(
            parents=True,
            exist_ok=True,
        )

        for index, exp in enumerate(
            experiments
        ):

            on_progress({
                "type": "experiment_start",
                "experiment": exp["name"],
                "n_features": len(
                    exp["features"]
                ),
            })

            rows = evaluate_experiment(
                exp,
                progress_callback=on_progress,
                experiment_index=index,
                total_experiments=8,
            )

            result_rows.extend(
                rows
            )

            save_trained_model(
                exp,
                on_progress,
            )

        pd.DataFrame(
            result_rows
        ).to_csv(
            OUT / "optimization_comparison.csv",
            index=False,
            encoding="utf-8-sig",
        )

        st.cache_data.clear()

        progress.progress(
            1.0,
            text="모든 실험 완료",
        )

        st.success(
            "8개 실험 완료 · 모델 8개 저장"
        )

        st.dataframe(
            pd.DataFrame(result_rows),
            hide_index=True,
            width="stretch",
        )

    except Exception as error:

        st.error(
            f"실험 오류: {error}"
        )

    st.stop()


# ============================================================
# 13. 결과 불러오기
# ============================================================

results = result_file(
    "optimization_comparison.csv"
)


# ============================================================
# 14. 프로젝트 개요
# ============================================================

if menu == "프로젝트 개요":

    render_header(
        "🎬 Trailer Lab",
        "영화 흥행 예측 및 예고편 분석 시스템",
    )

    st.write(
        "기존 영화 40편의 학습 데이터를 "
        "8가지 특징 조합으로 분석하고, "
        "신규 MP4 예고편에서 영상 특징을 "
        "추출하여 MPI를 산출합니다."
    )

    overview = pd.DataFrame([
        {
            "실험": exp["name"],
            "영화 수": len(exp["X"]),
            "특징 수": len(exp["features"]),
            "원본 null": int(
                exp["X"]
                .isna()
                .sum()
                .sum()
            ),
            "모델 저장 여부": (
                MODEL_DIR
                / f"{exp['key']}_model.joblib"
            ).exists(),
        }
        for exp in experiments
    ])

    st.dataframe(
        overview,
        hide_index=True,
        width="stretch",
    )

    st.warning(
        "MP4 영상만으로 배우·감독 이력, "
        "온라인 댓글, 검색 관심도 등의 "
        "특징은 알 수 없습니다. "
        "추가 데이터를 입력해야 합니다."
    )


# ============================================================
# 15. 분석 파이프라인
# ============================================================

elif menu == "분석 파이프라인":

    render_header(
        "분석 파이프라인",
        "데이터 수집부터 MPI 산출까지",
    )

    st.markdown(
        """
### 전체 분석 과정

1. **기존 영화 40편 × 8개 데이터셋**
   - 각 실험의 특징값을 독립적으로 로딩
   - 기존 결측값은 그대로 유지

2. **로지스틱 회귀 모델 비교**
   - L2 기본 모델
   - L1 정규화 모델
   - 48개 조합 최적화 모델

3. **모델 평가**
   - 외부 Stratified 5-Fold
   - 최적화 모델의 내부 Stratified 3-Fold
   - 정확도, 정밀도, 재현율, F1, AUC

4. **신규 영화 MP4 분석**
   - 컷 전환 횟수
   - 어두운 프레임 비율
   - OCR 기반 텍스트 영역 특징

5. **추가 데이터 결합**
   - 배우 및 감독 이력
   - 개봉 시장 정보
   - 온라인 반응 및 검색 관심도

6. **MPI 흥행 평가**
   - 저장된 모델로 BEP 예측
   - MPI 점수 산출
   - 영역별 세부 특징
   - 유사 영화 비교
   - 주요 모델 기여 요인
   - 최종 MPI 리포트
        """
    )

    st.info(
        "신규 영화 분석에서는 저장된 모델을 "
        "사용하며 다시 학습하지 않습니다."
    )


# ============================================================
# 16. 데이터 관리
# ============================================================

elif menu == "데이터 관리":

    render_header(
        "데이터 관리",
        "학습용 데이터 및 결측 현황",
    )

    exp = choose_experiment(
        "data_experiment"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "영화 수",
        len(exp["X"]),
    )

    c2.metric(
        "특징 수",
        len(exp["features"]),
    )

    c3.metric(
        "결측값 수",
        int(
            exp["X"]
            .isna()
            .sum()
            .sum()
        ),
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
            "결측값 수": (
                exp["X"]
                .isna()
                .sum()
                .values
            ),
            "결측률 (%)": (
                exp["X"]
                .isna()
                .mean()
                .values
                * 100
            ).round(1),
        })

        st.dataframe(
            missing,
            hide_index=True,
            width="stretch",
        )

        st.bar_chart(
            missing.set_index(
                "특징"
            )["결측률 (%)"]
        )


# ============================================================
# 17. 모델 결과표
# ============================================================

elif menu == "모델 결과표":

    render_header(
        "모델 결과표",
        "8개 데이터셋 × 3개 로지스틱 회귀 모델",
    )

    if results is None:

        st.warning(
            "먼저 전체 실험을 실행하세요."
        )

    else:

        pivot = (
            results.pivot(
                index="experiment",
                columns="model",
                values="accuracy",
            )
            .rename(
                columns=LABELS
            )
        )

        st.markdown(
            "#### 정확도 점수 (%)"
        )

        st.dataframe(
            (pivot * 100).round(1),
            width="stretch",
        )

        st.bar_chart(
            pivot * 100
        )

        st.markdown(
            "#### 세부 성능 지표"
        )

        st.dataframe(
            results,
            hide_index=True,
            width="stretch",
        )

        download(
            results,
            "optimization_comparison.csv",
            "download_comparison",
        )


# ============================================================
# 18. 종합 결과 해석
# ============================================================

elif menu == "종합 결과 해석":

    render_header(
        "종합 결과 해석",
        "기존 영화 교차검증 결과",
    )

    exp = choose_experiment(
        "interpret_experiment"
    )

    if results is not None:

        selected_result = results[
            results["experiment"]
            == exp["name"]
        ]

        st.dataframe(
            selected_result,
            hide_index=True,
            width="stretch",
        )

    predictions = result_file(
        f"{exp['key']}_predictions.csv"
    )

    if predictions is not None:

        st.markdown(
            "#### 기존 영화별 예측 결과"
        )

        st.dataframe(
            predictions,
            hide_index=True,
            width="stretch",
        )

        download(
            predictions,
            "oof_predictions.csv",
            "download_oof",
        )

    settings = result_file(
        f"{exp['key']}_settings.csv"
    )

    if settings is not None:

        with st.expander(
            "Fold별 최적 설정"
        ):

            st.dataframe(
                settings,
                width="stretch",
            )

    st.caption(
        "이 화면은 기존 40편의 "
        "Out-of-Fold 검증 결과입니다."
    )


# ============================================================
# 19. 신규 영화 시연
# MP4 업로드 / 분석 / 진행률 / 예측
# ============================================================

elif menu == "신규 영화 시연":

    render_header(
        "신규 영화 시연",
        "MP4 예고편 업로드 및 자동 영상 분석",
    )

    mode = st.radio(
        "입력 방식",
        [
            "🎞 MP4 예고편 분석",
            "📊 전처리 엑셀/CSV만 분석",
        ],
        horizontal=True,
    )

    exp = choose_experiment(
        "new_experiment",
        default=2,
    )

    st.caption(
        f"선택 모델: {exp['name']} · "
        f"입력 특징 {len(exp['features'])}개"
    )

    video_file = None
    other_file = None
    other_df = None
    title = ""
    use_ocr = False
    manual = {}
    allow_missing = False

    # --------------------------------------------------------
    # 19-1. MP4 업로드
    # --------------------------------------------------------

    if mode.startswith("🎞"):

        video_file = st.file_uploader(
            "신규 영화 예고편 MP4 업로드",
            type=["mp4"],
            key="upload_mp4",
        )

        if video_file is not None:

            st.video(
                video_file
            )

            title = st.text_input(
                "영화 제목",
                value=Path(
                    video_file.name
                ).stem,
            )

        else:

            title = st.text_input(
                "영화 제목"
            )

        other_file = st.file_uploader(
            (
                "추가 특징 데이터 업로드 "
                "(엑셀 또는 CSV, 선택)"
            ),
            type=["xlsx", "csv"],
            key="upload_extra",
        )

        video_features = [
            feature
            for feature in VIDEO_FEATURES
            if feature in exp["features"]
        ]

        if video_features:

            use_ocr = st.checkbox(
                "OCR로 화면 텍스트 면적 분석",
                value=True,
            )

            st.caption(
                "한국어·영어 OCR을 사용하며, "
                "처음 실행하면 모델 다운로드가 "
                "필요할 수 있습니다."
            )

        st.info(
            "MP4에서 계산한 영상 특징은 "
            "업로드한 엑셀의 동일한 영상 특징보다 "
            "우선 적용됩니다."
        )

        # ----------------------------------------------------
        # 수동 특징 입력
        # ----------------------------------------------------

        with st.expander(
            "추가 특징값 수동 입력",
            expanded=other_file is None,
        ):

            for feature in exp["features"]:

                if feature not in VIDEO_FEATURES:

                    manual[feature] = (
                        st.number_input(
                            FEATURE_NAMES.get(
                                feature,
                                feature,
                            ),
                            value=None,
                            placeholder="미입력 (null)",
                            format="%.6f",
                            key=f"manual_{feature}",
                        )
                    )

        allow_missing = st.checkbox(
            (
                "부족한 특징을 null로 처리하고 "
                "저장 모델의 결측 대체 기능 사용 "
                "(실험용)"
            ),
            value=False,
        )

        if other_file is not None:

            try:

                other_df = read_table(
                    other_file
                )

                st.markdown(
                    "#### 추가 데이터 미리보기"
                )

                st.dataframe(
                    other_df.fillna("null"),
                    hide_index=True,
                    width="stretch",
                )

            except Exception as error:

                st.error(
                    f"추가 데이터 읽기 실패: {error}"
                )

                other_df = None

    # --------------------------------------------------------
    # 19-2. 전처리 데이터만 업로드
    # --------------------------------------------------------

    else:

        data_file = st.file_uploader(
            "전처리 완료 CSV/XLSX 업로드",
            type=["xlsx", "csv"],
            key="upload_data",
        )

        if data_file is not None:

            try:

                other_df = read_table(
                    data_file
                )

                st.dataframe(
                    other_df.fillna("null"),
                    hide_index=True,
                    width="stretch",
                )

            except Exception as error:

                st.error(
                    f"파일 읽기 실패: {error}"
                )

    # --------------------------------------------------------
    # 19-3. 입력 데이터 템플릿
    # --------------------------------------------------------

    with st.expander(
        "신규 영화 입력 템플릿"
    ):

        template = pd.DataFrame([
            {
                "movie_title": "신규 영화",
                **{
                    feature: np.nan
                    for feature in exp["features"]
                },
            }
        ])

        download(
            template,
            "new_movie_template.csv",
            "download_template",
        )

    # --------------------------------------------------------
    # 19-4. 분석 버튼
    # --------------------------------------------------------

    if mode.startswith("🎞"):

        ready = (
            video_file is not None
            and bool(title.strip())
        )

    else:

        ready = other_df is not None

    clicked = st.button(
        (
            "▶ 영상 분석 및 MPI 계산 시작"
            if mode.startswith("🎞")
            else "▶ MPI 계산 시작"
        ),
        type="primary",
        width="stretch",
        disabled=not ready,
    )

    # --------------------------------------------------------
    # 19-5. 실제 분석 진행률
    # --------------------------------------------------------

    if clicked:

        progress = st.progress(
            0,
            text="분석 준비 중",
        )

        status = st.empty()
        logs = []

        def update_progress(
            value,
            message,
        ):

            progress.progress(
                float(
                    np.clip(
                        value,
                        0,
                        1,
                    )
                ),
                text=message,
            )

            if (
                not logs
                or logs[-1] != message
            ):

                logs.append(message)

                status.code(
                    "\n".join(
                        logs[-8:]
                    ),
                    language="text",
                )

        try:

            video_summary = None

            # ------------------------------------------------
            # MP4 분석
            # ------------------------------------------------

            if mode.startswith("🎞"):

                update_progress(
                    0.01,
                    "MP4 업로드 파일 확인 중",
                )

                with NamedTemporaryFile(
                    suffix=".mp4",
                    delete=False,
                ) as temp:

                    temp_path = Path(
                        temp.name
                    )

                    video_file.seek(0)

                    while True:

                        chunk = video_file.read(
                            1024 * 1024
                        )

                        if not chunk:
                            break

                        temp.write(chunk)

                try:

                    video_summary = analyze_trailer(
                        temp_path,
                        progress=lambda p, msg: (
                            update_progress(
                                0.07 + 0.72 * p,
                                msg,
                            )
                        ),
                        use_ocr=use_ocr,
                    )

                finally:

                    temp_path.unlink(
                        missing_ok=True
                    )

                update_progress(
                    0.82,
                    "영상 특징 추출 완료 · 추가 데이터 통합",
                )

                # --------------------------------------------
                # 추가 데이터가 있으면 사용
                # --------------------------------------------

                if other_df is not None:

                    if len(
                        other_df.dropna(
                            how="all"
                        )
                    ) != 1:

                        raise ValueError(
                            "MP4 하나와 결합하는 "
                            "추가 데이터는 영화 1행이어야 합니다."
                        )

                    df = (
                        other_df
                        .dropna(how="all")
                        .reset_index(drop=True)
                        .copy()
                    )

                else:

                    df = pd.DataFrame([
                        {
                            "movie_title": title,
                        }
                    ])

                df.loc[
                    0,
                    "movie_title",
                ] = title.strip()

                # --------------------------------------------
                # 수동 입력값 결합
                # --------------------------------------------

                for (
                    feature,
                    value,
                ) in manual.items():

                    if (
                        feature not in df.columns
                        or pd.isna(
                            df.loc[0, feature]
                        )
                    ):

                        df.loc[
                            0,
                            feature,
                        ] = value

                # --------------------------------------------
                # 영상 특징값 우선 적용
                # --------------------------------------------

                for feature in VIDEO_FEATURES:

                    if feature in exp["features"]:

                        df.loc[
                            0,
                            feature,
                        ] = video_summary[
                            feature
                        ]

                # --------------------------------------------
                # 존재하지 않는 컬럼은 NaN
                # --------------------------------------------

                for feature in exp["features"]:

                    if feature not in df.columns:

                        df[feature] = np.nan

                # --------------------------------------------
                # 누락 특징 검증
                # --------------------------------------------

                missing = [
                    feature
                    for feature in exp["features"]
                    if pd.isna(
                        df.loc[0, feature]
                    )
                ]

                if (
                    missing
                    and not allow_missing
                ):

                    raise ValueError(
                        "미입력 특징: "
                        + ", ".join(missing)
                        + "\n추가 데이터 입력 또는 "
                        "결측 처리 동의가 필요합니다."
                    )

            else:

                df = other_df

            # ------------------------------------------------
            # 전처리 입력 검증
            # ------------------------------------------------

            update_progress(
                0.87,
                "입력 특징 검증 중",
            )

            df, titles, X = prepare_table(
                df,
                exp,
            )

            # ------------------------------------------------
            # 저장 모델 로딩
            # ------------------------------------------------

            update_progress(
                0.91,
                "저장된 로지스틱 회귀 모델 불러오는 중",
            )

            payload = load_trained_model(
                exp
            )

            if (
                payload["features"]
                != list(exp["features"])
            ):

                raise ValueError(
                    "저장 모델과 현재 입력 특징의 "
                    "목록 또는 순서가 다릅니다."
                )

            # ------------------------------------------------
            # BEP 및 MPI 예측
            # ------------------------------------------------

            update_progress(
                0.96,
                "BEP 및 MPI 계산 중",
            )

            probabilities = (
                payload["model"]
                .predict_proba(
                    X[
                        payload["features"]
                    ]
                )[:, 1]
            )

            output = pd.DataFrame({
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
                    X.isna()
                    .sum(axis=1)
                    .values
                ),
            })

            # ------------------------------------------------
            # 결과 저장
            # ------------------------------------------------

            st.session_state[
                "mp4_result"
            ] = {
                "exp": exp["key"],
                "output": output,
                "X": X,
                "df": df,
                "payload": payload,
                "video": video_summary,
                "input_type": mode,
            }

            update_progress(
                1.0,
                "분석 완료 · MPI 리포트 생성 완료",
            )

            st.success(
                "분석이 완료되었습니다. "
                "사이드바의 'MPI 흥행 평가'에서 "
                "상세 결과를 확인하세요."
            )

        except Exception as error:

            st.error(
                f"분석 실패: {error}"
            )

    # --------------------------------------------------------
    # 19-6. 신규 영화 시연 결과 요약
    # --------------------------------------------------------

    saved = st.session_state.get(
        "mp4_result"
    )

    if saved is not None:

        st.markdown(
            "### 최근 분석 결과"
        )

        st.dataframe(
            saved["output"],
            hide_index=True,
            width="stretch",
        )

        download(
            saved["output"],
            "mpi_result.csv",
            "download_new_result",
        )

        # --------------------------------------------
        # MP4 영상 특징만 표시
        # --------------------------------------------

        if saved["video"] is not None:

            st.markdown(
                "#### MP4 영상에서 추출한 특징"
            )

            video_table = (
                pd.DataFrame([
                    saved["video"]
                ])
                .T
                .rename(
                    columns={
                        0: "측정값",
                    }
                )
            )

            st.dataframe(
                video_table,
                width="stretch",
            )

        st.info(
            "MPI 종합 점수와 영역별 세부 분석은 "
            "왼쪽 사이드바의 "
            "'MPI 흥행 평가'에서 확인할 수 있습니다."
        )


# ============================================================
# 20. MPI 흥행 평가
# 저장된 분석 결과만 표시
# ============================================================

elif menu == "MPI 흥행 평가":

    render_header(
        "MPI 흥행 평가",
        "신규 영화 분석 결과 및 종합 리포트",
    )

    saved = st.session_state.get(
        "mp4_result"
    )

    # --------------------------------------------------------
    # 분석한 영화가 없는 경우
    # --------------------------------------------------------

    if saved is None:

        st.info(
            "아직 분석한 신규 영화가 없습니다. "
            "사이드바의 '신규 영화 시연'에서 "
            "MP4 또는 전처리 데이터 분석을 "
            "먼저 진행하세요."
        )

        st.stop()

    # --------------------------------------------------------
    # 분석에 사용한 실험 확인
    # --------------------------------------------------------

    exp = EXP.get(
        saved["exp"]
    )

    if exp is None:

        st.error(
            "분석에 사용한 실험 정보를 찾을 수 없습니다. "
            "신규 영화 시연에서 다시 분석하세요."
        )

        st.stop()

    st.caption(
        f"분석 기준: {exp['name']} · "
        f"입력 방식: {saved['input_type']}"
    )

    # --------------------------------------------------------
    # MPI 종합 평가
    # --------------------------------------------------------

    render_mpi_report(
        exp=exp,
        df=saved["df"],
        X=saved["X"],
        output=saved["output"],
        payload=saved["payload"],
        video_summary=saved["video"],
    )

    # --------------------------------------------------------
    # 전체 예측 결과표
    # --------------------------------------------------------

    st.markdown(
        "#### 전체 영화 예측 결과"
    )

    st.dataframe(
        saved["output"],
        hide_index=True,
        width="stretch",
    )

    download(
        saved["output"],
        "mpi_result.csv",
        "download_mpi_result",
    )
