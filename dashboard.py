
"""
Trailer Lab Streamlit Dashboard

기능:
1. 학습 엑셀 8개 로딩
2. 실시간 로지스틱 회귀 분석 과정
3. 전체 모델 정확도 점수 비교
4. 영화별 MPI 점수
5. 오분류 영화 및 최적 설정 확인
6. 저장 모델을 이용한 신규 영화 예측
"""

from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

from logistic_analysis import load_experiments

from optimize_models import (
    OUT,
    MODEL_DIR,
    SEARCH_COMBINATIONS,
    run_optimization,
    load_trained_model
)


# ============================================================
# 1. Streamlit 웹 설정
# ============================================================

st.set_page_config(
    page_title="Trailer Lab",
    page_icon="🎬",
    layout="wide"
)

st.markdown(
    """
    <style>

    .stApp {
        background-color: #17191f;
        color: #f0f2f7;
    }

    [data-testid="stSidebar"] {
        background-color: #222630;
    }

    [data-testid="stMetric"] {
        background-color: #252a34;
        border: 1px solid #394150;
        border-radius: 12px;
        padding: 12px;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 1.5rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 2. 모델 이름
# ============================================================

LABELS = {
    "baseline": "기존 L2 모델",
    "l1": "L1 정규화 모델",
    "optimized": "최적화 모델"
}

METHODS = list(LABELS)


# ============================================================
# 3. 결과 CSV 읽기
# ============================================================

@st.cache_data(show_spinner=False)
def read_csv_cached(path, modified_time):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def get_result(filename):

    path = OUT / filename

    if not path.exists():
        return None

    return read_csv_cached(
        str(path),
        path.stat().st_mtime_ns
    )


# ============================================================
# 4. CSV 다운로드
# ============================================================

def download_csv(df, filename, key):

    st.download_button(
        "📥 CSV 다운로드",
        data=df.to_csv(
            index=False,
            na_rep="null"
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=key
    )


# ============================================================
# 5. 신규 영화 파일 읽기
# ============================================================

def read_uploaded_file(uploaded):

    content = uploaded.getvalue()

    if uploaded.name.lower().endswith(".csv"):

        try:

            return pd.read_csv(
                BytesIO(content),
                encoding="utf-8-sig",
                na_values=[
                    "null",
                    "NULL",
                    ""
                ]
            )

        except UnicodeError:

            return pd.read_csv(
                BytesIO(content),
                encoding="cp949",
                na_values=[
                    "null",
                    "NULL",
                    ""
                ]
            )

    book = pd.ExcelFile(
        BytesIO(content)
    )

    sheet = (
        "학습데이터"
        if "학습데이터" in book.sheet_names
        else book.sheet_names[0]
    )

    return pd.read_excel(
        book,
        sheet_name=sheet,
        na_values=[
            "null",
            "NULL",
            ""
        ]
    )


# ============================================================
# 6. 신규 영화 특징값 검증
# ============================================================

def prepare_new_data(df, exp):

    data = df.copy()

    data.columns = (
        data.columns
        .astype(str)
        .str.strip()
    )

    if data.columns.duplicated().any():
        raise ValueError(
            "중복된 열 이름이 있습니다."
        )

    if "movie_title" not in data.columns:
        raise ValueError(
            "movie_title 열이 필요합니다."
        )

    if len(data) < 1:
        raise ValueError(
            "최소 1편 이상의 영화가 필요합니다."
        )

    names = (
        data["movie_title"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if (
        (names == "").any()
        or names.duplicated().any()
    ):
        raise ValueError(
            "영화 제목이 비어 있거나 중복되었습니다."
        )

    training_titles = set(
        exp["df"]["movie_title"]
        .astype(str)
        .str.strip()
    )

    if set(names) & training_titles:
        raise ValueError(
            "기존 학습 영화와 중복된 영화가 있습니다."
        )

    missing_columns = [
        feature
        for feature in exp["features"]
        if feature not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "누락된 특징 열: "
            + ", ".join(missing_columns)
        )

    X = data[
        exp["features"]
    ].copy()

    for col in X.columns:

        if not pd.api.types.is_numeric_dtype(
            X[col]
        ):

            X[col] = (
                X[col]
                .astype("string")
                .str.replace(
                    ",",
                    "",
                    regex=False
                )
            )

        X[col] = pd.to_numeric(
            X[col],
            errors="raise"
        )

    if np.isinf(
        X.to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "무한대 특징값이 있습니다."
        )

    if X.isna().all(axis=1).any():
        raise ValueError(
            "모든 특징이 null인 영화는 예측할 수 없습니다."
        )

    return names, X


# ============================================================
# 7. 학습 엑셀 8개 로딩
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

except Exception as error:

    st.error(
        f"데이터 로딩 실패: {error}"
    )

    st.stop()

if len(experiments) != 8:

    st.error(
        "master_train_01~08.xlsx 파일 "
        "8개가 필요합니다. "
        f"현재 {len(experiments)}개입니다."
    )

    st.stop()


EXPERIMENTS = {
    exp["key"]: exp
    for exp in experiments
}


# ============================================================
# 8. 데이터셋 선택
# ============================================================

def choose_experiment(key, last=False):

    keys = list(EXPERIMENTS)

    selected = st.selectbox(
        "데이터셋 선택",
        keys,
        index=(
            len(keys) - 1
            if last
            else 0
        ),
        format_func=lambda k: EXPERIMENTS[k]["name"],
        key=key
    )

    return EXPERIMENTS[selected]


# ============================================================
# 9. MPI 점수 계산
# ============================================================

def calculate_mpi(probabilities):

    values = np.asarray(
        probabilities,
        dtype=float
    )

    return np.round(
        np.clip(values, 0, 1) * 100,
        1
    )


# ============================================================
# 10. 기존 영화별 MPI 결과 생성
# ============================================================

def build_movie_table(exp):

    predictions = get_result(
        f"{exp['key']}_predictions.csv"
    )

    if predictions is None:
        return None

    table = pd.DataFrame({
        "영화": predictions["movie_title"],
        "실제 BEP": predictions["actual"].map({
            0: "미달",
            1: "달성"
        }),
        "검증 Fold": predictions["fold"]
    })

    for method in METHODS:

        label = LABELS[method]

        probability = predictions[
            f"{method}_prob"
        ].astype(float)

        predicted = (
            probability >= 0.5
        ).astype(int)

        table[
            f"{label} MPI"
        ] = calculate_mpi(
            probability
        )

        table[
            f"{label} BEP"
        ] = predicted.map({
            0: "미달",
            1: "달성"
        })

        table[
            f"{label} 정답"
        ] = np.where(
            predicted.to_numpy()
            == predictions["actual"].to_numpy(),
            "O",
            "X"
        )

    return table


# ============================================================
# 11. 모델 결과표 공통 화면
# ============================================================

def show_model_results():

    comparison = get_result(
        "optimization_comparison.csv"
    )

    if comparison is None:

        st.warning(
            "먼저 전체 실험을 실행하세요."
        )

        return

    # --------------------------------------------------------
    # 11-1. 전체 정확도 점수표
    # --------------------------------------------------------

    st.subheader(
        "① 전체 8개 데이터셋 정확도 비교"
    )

    score_table = comparison.pivot(
        index="experiment",
        columns="model",
        values="accuracy"
    )

    score_table = score_table.reindex(
        index=[
            exp["name"]
            for exp in experiments
        ],
        columns=METHODS
    )

    score_table = (
        score_table.rename(
            columns=LABELS
        ) * 100
    )

    st.caption(
        "정확도 점수 = Accuracy × 100. "
        "영화 40편 중 정답을 맞힌 비율입니다."
    )

    st.dataframe(
        score_table.style.format(
            "{:.1f}점"
        ),
        use_container_width=True
    )

    st.bar_chart(
        score_table
    )

    # --------------------------------------------------------
    # 11-2. 최고 성능
    # --------------------------------------------------------

    valid = comparison.dropna(
        subset=["accuracy"]
    )

    if not valid.empty:

        best = valid.loc[
            valid["accuracy"].idxmax()
        ]

        a, b, c = st.columns(3)

        a.metric(
            "최고 정확도 점수",
            f"{best['accuracy'] * 100:.1f}점"
        )

        b.metric(
            "최고 모델",
            LABELS[
                best["model"]
            ]
        )

        c.metric(
            "데이터셋",
            best["experiment"]
        )

    # --------------------------------------------------------
    # 11-3. 전체 성능 지표
    # --------------------------------------------------------

    st.subheader(
        "② 전체 모델 평가 지표"
    )

    metrics = comparison.copy()

    metrics["model"] = (
        metrics["model"]
        .map(LABELS)
    )

    metrics["정확도 점수"] = np.round(
        metrics["accuracy"] * 100,
        1
    )

    st.dataframe(
        metrics,
        hide_index=True,
        use_container_width=True
    )

    download_csv(
        metrics,
        "all_model_scores.csv",
        "download_all_scores"
    )

    # --------------------------------------------------------
    # 11-4. 평균 MPI 점수
    # --------------------------------------------------------

    st.subheader(
        "③ 데이터셋별 평균 MPI"
    )

    mpi_rows = []

    for exp in experiments:

        predictions = get_result(
            f"{exp['key']}_predictions.csv"
        )

        row = {
            "데이터셋": exp["name"]
        }

        for method in METHODS:

            if predictions is None:

                row[LABELS[method]] = np.nan

            else:

                probability = predictions[
                    f"{method}_prob"
                ].astype(float)

                row[LABELS[method]] = round(
                    float(probability.mean() * 100),
                    1
                )

        mpi_rows.append(row)

    mpi_table = pd.DataFrame(
        mpi_rows
    ).set_index(
        "데이터셋"
    )

    st.dataframe(
        mpi_table,
        use_container_width=True
    )

    st.bar_chart(
        mpi_table
    )

    st.caption(
        "MPI는 BEP 달성 모델 출력값 × 100입니다. "
        "평균 MPI는 모델의 정확도나 품질 점수가 "
        "아니며 실제 흥행 확률로 보정된 "
        "수치도 아닙니다."
    )

    # --------------------------------------------------------
    # 11-5. 영화별 MPI 결과
    # --------------------------------------------------------

    st.subheader(
        "④ 영화별 MPI 및 BEP 예측"
    )

    exp = choose_experiment(
        "result_experiment",
        last=True
    )

    movie_table = build_movie_table(
        exp
    )

    if movie_table is not None:

        st.dataframe(
            movie_table,
            hide_index=True,
            use_container_width=True
        )

        mpi_columns = [
            f"{LABELS[method]} MPI"
            for method in METHODS
        ]

        st.bar_chart(
            movie_table.set_index(
                "영화"
            )[mpi_columns]
        )

        # 세 모델 모두 틀린 영화
        correct_columns = [
            f"{LABELS[method]} 정답"
            for method in METHODS
        ]

        wrong = (
            movie_table[correct_columns]
            == "X"
        ).all(axis=1)

        st.metric(
            "세 모델 공통 오분류",
            int(wrong.sum())
        )

        if wrong.any():

            st.dataframe(
                movie_table.loc[wrong],
                hide_index=True,
                use_container_width=True
            )

        download_csv(
            movie_table,
            "movie_mpi_scores.csv",
            "download_movie_scores"
        )

    # --------------------------------------------------------
    # 11-6. Fold별 최적화 설정
    # --------------------------------------------------------

    st.subheader(
        "⑤ Fold별 최적화 설정"
    )

    settings = get_result(
        f"{exp['key']}_settings.csv"
    )

    if settings is not None:

        st.dataframe(
            settings,
            hide_index=True,
            use_container_width=True
        )


# ============================================================
# 12. 사이드바
# ============================================================

st.sidebar.title(
    "🎬 Trailer Lab"
)

st.sidebar.caption(
    "영화 40편 × 8개 학습 실험"
)

menu = st.sidebar.radio(
    "메뉴",
    [
        "프로젝트 개요",
        "분석 파이프라인",
        "데이터 관리",
        "모델 결과표",
        "종합 결과 해석",
        "신규 영화 시연"
    ]
)

st.sidebar.divider()

st.sidebar.metric(
    "최적화 설정",
    f"{SEARCH_COMBINATIONS}개 조합"
)

run_clicked = st.sidebar.button(
    "▶ 전체 실험 실행 / 모델 저장",
    type="primary",
    use_container_width=True
)

st.title(
    "🎬 Trailer Lab"
)

st.caption(
    "8개 데이터셋 · 로지스틱 회귀 · "
    "48개 최적화 조합 · MPI 점수"
)

st.divider()


# ============================================================
# 13. 전체 실험 실행
# ============================================================

if run_clicked:

    st.header(
        "실시간 분석 진행 상황"
    )

    # --------------------------------------------------------
    # 13-1. 진행률 지표
    # --------------------------------------------------------

    a, b, c = st.columns(3)

    progress_metric = a.empty()
    fold_metric = b.empty()
    saved_metric = c.empty()

    progress_metric.metric(
        "진행률",
        "0%"
    )

    fold_metric.metric(
        "완료 Fold",
        "0/40"
    )

    saved_metric.metric(
        "저장 모델",
        "0/8"
    )

    progress_bar = st.progress(
        0.0,
        text="분석 준비 중"
    )

    current_status = st.empty()

    st.subheader(
        "실험별 진행 상태"
    )

    status_area = st.empty()

    st.subheader(
        "실시간 분석 로그"
    )

    log_area = st.empty()

    st.subheader(
        "완료된 실험 결과"
    )

    result_area = st.empty()

    # --------------------------------------------------------
    # 13-2. 상태 변수
    # --------------------------------------------------------

    states = {
        exp["name"]: "대기"
        for exp in experiments
    }

    logs = []
    completed_rows = []

    # nonlocal SyntaxError 방지
    saved_models = [0]

    # --------------------------------------------------------
    # 13-3. 화면 갱신
    # --------------------------------------------------------

    def refresh_status():

        status_df = pd.DataFrame([
            {
                "실험": name,
                "상태": value
            }
            for name, value in states.items()
        ])

        status_area.dataframe(
            status_df,
            hide_index=True,
            use_container_width=True
        )

        log_area.code(
            "\n".join(logs[-25:]),
            language="text"
        )

    # --------------------------------------------------------
    # 13-4. 실시간 분석 콜백
    # --------------------------------------------------------

    def update_progress(event):

        event_type = event["type"]

        name = event.get(
            "experiment",
            ""
        )

        # 실험 시작
        if event_type == "experiment_start":

            states[name] = "분석 중"

            current_status.info(
                f"{name}\n\n"
                f"영화 {event['n_movies']}편 · "
                f"특징 {event['n_features']}개 · "
                f"원본 null {event['missing']}개"
            )

            logs.append(
                f"▶ {name} 분석 시작"
            )

        # Fold 시작
        elif event_type == "fold_start":

            fold = event["fold"]

            states[name] = (
                f"Fold {fold}/5 진행 중"
            )

            logs.append(
                f"[{name}] Fold {fold}/5 시작"
            )

        # 모델 학습 단계
        elif event_type == "stage_complete":

            logs.append(
                f"  {event['stage']}"
            )

        # Fold 완료
        elif event_type == "fold_complete":

            chosen = event["selected"]

            completed = event["completed_folds"]
            total = event["total_folds"]

            rate = float(
                event["progress"]
            )

            progress_metric.metric(
                "진행률",
                f"{rate:.0%}"
            )

            fold_metric.metric(
                "완료 Fold",
                f"{completed}/{total}"
            )

            progress_bar.progress(
                rate,
                text=(
                    f"외부 Fold {completed}/{total} 완료"
                )
            )

            logs.append(
                f"✓ {name} | Fold {event['fold']} "
                f"| {chosen['penalty']} "
                f"| C={chosen['C']} "
                f"| {chosen['imputer']} "
                f"| indicator={chosen['add_indicator']} "
                f"| {chosen['scaler']} "
                f"| 내부 정확도 "
                f"{chosen['inner_accuracy']:.1%}"
            )

        # 최종 모델 학습
        elif event_type == "model_start":

            states[name] = "최종 모델 학습 중"

            current_status.info(
                f"{name}\n\n"
                "기존 영화 40편으로 "
                "최종 모델을 학습하고 있습니다."
            )

            logs.append(
                f"최종 모델 학습: {name}"
            )

        # 모델 저장 완료
        elif event_type == "model_saved":

            saved_models[0] += 1

            saved_metric.metric(
                "저장 모델",
                f"{saved_models[0]}/8"
            )

            logs.append(
                f"모델 저장 완료: {name}"
            )

        # 실험 하나 완료
        elif event_type == "experiment_complete":

            states[name] = "완료"

            completed_rows.extend(
                event["rows"]
            )

            completed_df = pd.DataFrame(
                completed_rows
            )

            completed_df["정확도 점수"] = np.round(
                completed_df["accuracy"] * 100,
                1
            )

            completed_df["model"] = (
                completed_df["model"]
                .map(LABELS)
            )

            result_area.dataframe(
                completed_df[
                    [
                        "experiment",
                        "model",
                        "정확도 점수",
                        "f1",
                        "roc_auc"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

        # 전체 완료
        elif event_type == "all_complete":

            progress_bar.progress(
                1.0,
                text="전체 분석 완료"
            )

            progress_metric.metric(
                "진행률",
                "100%"
            )

            current_status.success(
                "8개 데이터셋 분석과 "
                "모델 저장이 완료되었습니다."
            )

            logs.append(
                "■ 전체 8개 실험 완료"
            )

        refresh_status()

    refresh_status()

    # --------------------------------------------------------
    # 13-5. 실제 전체 분석 시작
    # --------------------------------------------------------

    try:

        run_optimization(
            progress_callback=update_progress
        )

        st.cache_data.clear()

        st.success(
            "전체 분석 완료! "
            "아래에서 8개 실험 결과를 확인하세요."
        )

        st.divider()

        st.header(
            "🏆 전체 실험 최종 결과"
        )

        show_model_results()

    except Exception as error:

        st.error(
            f"분석 중 오류가 발생했습니다: {error}"
        )

    st.stop()


# ============================================================
# 14. 프로젝트 개요
# ============================================================

if menu == "프로젝트 개요":

    st.header(
        "프로젝트 개요"
    )

    st.write(
        "기존 영화 40편에 대해 "
        "8개 독립 특징 조합을 사용하여 "
        "BEP 달성 여부를 분류합니다."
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
            )
        }
        for exp in experiments
    ])

    st.dataframe(
        overview,
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "전체 실험 실행 버튼은 8개 데이터셋을 "
        "각각 학습하고 성능을 평가한 뒤 "
        "최종 모델 8개를 저장합니다.\n\n"
        "신규 영화 시연에서는 저장된 모델로 "
        "신규 데이터만 예측합니다."
    )


# ============================================================
# 15. 분석 파이프라인
# ============================================================

elif menu == "분석 파이프라인":

    st.header(
        "분석 파이프라인"
    )

    st.markdown(
        """
### 1. 학습 데이터 준비
- 기존 영화 40편
- master_train_01~08.xlsx
- 8개 독립 실험
- 원본 null 보존
- comparison.csv 제외

### 2. 외부 5-Fold 교차검증
- 기존 L2 모델
- L1 정규화 모델
- 48개 설정 최적화 모델

### 3. 내부 3-Fold 최적화
- 중앙값 / KNN 결측값 대체
- add_indicator False / True
- StandardScaler / RobustScaler
- L1 / L2 정규화
- C = 0.05 / 0.5 / 2.0

### 4. 최종 모델 저장
- 각 데이터셋의 영화 40편으로 최종 학습
- trained_models 폴더에 모델 8개 저장

### 5. 전체 결과 분석
- 정확도 점수
- Precision / Recall / F1 / ROC-AUC
- 영화별 MPI
- 오분류 영화 확인

### 6. 신규 영화 예측
- 신규 데이터 업로드
- 저장 모델 불러오기
- 재학습 없이 BEP 예측 및 MPI 계산
        """
    )

    st.warning(
        "실제 사전 흥행 예측에서는 "
        "예측 시점 이후에만 알 수 있는 데이터를 "
        "입력하면 안 됩니다."
    )


# ============================================================
# 16. 데이터 관리
# ============================================================

elif menu == "데이터 관리":

    st.header(
        "데이터 관리"
    )

    exp = choose_experiment(
        "data_experiment"
    )

    a, b, c = st.columns(3)

    a.metric(
        "영화 수",
        len(exp["X"])
    )

    b.metric(
        "특징 수",
        len(exp["features"])
    )

    c.metric(
        "원본 null",
        int(exp["X"].isna().sum().sum())
    )

    tab1, tab2 = st.tabs([
        "원본 데이터",
        "결측 현황"
    ])

    with tab1:

        st.dataframe(
            exp["df"].fillna("null"),
            hide_index=True,
            use_container_width=True
        )

        download_csv(
            exp["df"],
            "training_data.csv",
            "download_training"
        )

    with tab2:

        missing = pd.DataFrame({
            "특징": exp["features"],
            "null 수": (
                exp["X"].isna().sum().values
            ),
            "결측률(%)": (
                100
                * exp["X"].isna().mean().values
            )
        })

        st.dataframe(
            missing,
            hide_index=True,
            use_container_width=True
        )

        st.bar_chart(
            missing.set_index("특징")[
                "결측률(%)"
            ]
        )


# ============================================================
# 17. 모델 결과표
# ============================================================

elif menu == "모델 결과표":

    st.header(
        "🏆 전체 8개 실험 결과표"
    )

    show_model_results()


# ============================================================
# 18. 종합 결과 해석
# ============================================================

elif menu == "종합 결과 해석":

    st.header(
        "종합 결과 해석"
    )

    exp = choose_experiment(
        "analysis_experiment"
    )

    comparison = get_result(
        "optimization_comparison.csv"
    )

    if comparison is None:

        st.warning(
            "먼저 전체 실험을 실행하세요."
        )

        st.stop()

    subset = comparison[
        comparison["experiment"] == exp["name"]
    ].copy()

    subset["model"] = (
        subset["model"].map(
            LABELS
        )
    )

    subset["정확도 점수"] = np.round(
        subset["accuracy"] * 100,
        1
    )

    st.subheader(
        "선택한 데이터셋의 모델 성능"
    )

    st.dataframe(
        subset,
        hide_index=True,
        use_container_width=True
    )

    # --------------------------------------------------------
    # 영화별 MPI 및 오분류
    # --------------------------------------------------------

    movie = build_movie_table(
        exp
    )

    if movie is not None:

        st.subheader(
            "영화별 MPI 및 예측 결과"
        )

        st.dataframe(
            movie,
            hide_index=True,
            use_container_width=True
        )

        for method in METHODS:

            label = LABELS[method]

            wrong = movie.loc[
                movie[
                    f"{label} 정답"
                ] == "X"
            ]

            with st.expander(
                f"{label} 오분류 영화 "
                f"{len(wrong)}편"
            ):

                st.dataframe(
                    wrong,
                    hide_index=True,
                    use_container_width=True
                )

    # --------------------------------------------------------
    # Fold별 최적화 설정
    # --------------------------------------------------------

    settings = get_result(
        f"{exp['key']}_settings.csv"
    )

    if settings is not None:

        st.subheader(
            "Fold별 최적화 설정"
        )

        st.dataframe(
            settings,
            hide_index=True,
            use_container_width=True
        )

    # --------------------------------------------------------
    # 혼동행렬
    # --------------------------------------------------------

    st.subheader(
        "모델별 혼동행렬"
    )

    for method in METHODS:

        confusion = get_result(
            f"{exp['key']}_{method}_confusion.csv"
        )

        with st.expander(
            LABELS[method]
        ):

            if confusion is not None:

                st.dataframe(
                    confusion,
                    hide_index=True,
                    use_container_width=True
                )


# ============================================================
# 19. 신규 영화 시연
# 8개 실험과 별도
# ============================================================

elif menu == "신규 영화 시연":

    st.header(
        "신규 영화 BEP 및 MPI 예측"
    )

    exp = choose_experiment(
        "new_experiment",
        last=True
    )

    st.caption(
        f"선택 모델: {exp['name']} | "
        f"학습 영화 {len(exp['X'])}편 | "
        f"특징 {len(exp['features'])}개"
    )

    # --------------------------------------------------------
    # 19-1. 입력 양식
    # --------------------------------------------------------

    template = pd.DataFrame({
        "movie_title": [
            "영화 A",
            "영화 B",
            "영화 C"
        ]
    })

    for feature in exp["features"]:

        template[feature] = np.nan

    st.download_button(
        "📥 신규 영화 입력 양식",
        data=template.to_csv(
            index=False,
            na_rep="null"
        ).encode("utf-8-sig"),
        file_name="new_movies_template.csv",
        mime="text/csv"
    )

    # --------------------------------------------------------
    # 19-2. 파일 업로드
    # --------------------------------------------------------

    uploaded = st.file_uploader(
        "신규 영화 CSV/XLSX 업로드",
        type=[
            "csv",
            "xlsx"
        ]
    )

    analyze = st.button(
        "▶ 신규 영화만 분석",
        type="primary",
        disabled=(uploaded is None),
        use_container_width=True
    )

    if uploaded is not None:

        try:

            incoming = read_uploaded_file(
                uploaded
            )

            st.dataframe(
                incoming.fillna("null"),
                hide_index=True,
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"업로드 오류: {error}"
            )

            incoming = None

    else:

        incoming = None

        st.info(
            "파일을 업로드하면 분석 버튼이 활성화됩니다."
        )

    # --------------------------------------------------------
    # 19-3. 저장 모델로 신규 영화 예측
    # --------------------------------------------------------

    if analyze and incoming is not None:

        try:

            with st.status(
                "신규 영화 예측 진행",
                expanded=True
            ) as status:

                st.write(
                    "1. 신규 영화 특징값 검증"
                )

                titles, X_new = prepare_new_data(
                    incoming,
                    exp
                )

                st.write(
                    "2. 저장된 최적화 모델 불러오기"
                )

                payload = load_trained_model(
                    exp
                )

                model = payload["model"]

                st.write(
                    "3. 신규 영화 BEP 및 MPI 계산"
                )

                # 기존 학습 데이터를 다시 학습하지 않음
                # fit() 호출 없음
                probabilities = (
                    model.predict_proba(
                        X_new[payload["features"]]
                    )[:, 1]
                )

                predicted = np.where(
                    probabilities >= 0.5,
                    "달성",
                    "미달"
                )

                null_count = (
                    X_new.isna()
                    .sum(axis=1)
                    .to_numpy()
                )

                output = pd.DataFrame({
                    "영화": titles.to_numpy(),
                    "MPI 점수": calculate_mpi(
                        probabilities
                    ),
                    "BEP 예측": predicted,
                    "모델 출력값": np.round(
                        probabilities,
                        4
                    ),
                    "null 개수": null_count,
                    "결측률(%)": np.round(
                        null_count
                        / len(exp["features"])
                        * 100,
                        1
                    )
                })

                status.update(
                    label="신규 영화 예측 완료",
                    state="complete"
                )

            st.subheader(
                "신규 영화 MPI 결과"
            )

            st.dataframe(
                output,
                hide_index=True,
                use_container_width=True
            )

            st.bar_chart(
                output.set_index("영화")[
                    "MPI 점수"
                ]
            )

            st.subheader(
                "사용한 최적화 모델 설정"
            )

            st.json(
                payload["params"]
            )

            download_csv(
                output,
                "new_movie_mpi.csv",
                "download_new_movie"
            )

            st.caption(
                "MPI는 모델의 BEP 달성 출력값에 "
                "100을 곱한 프로젝트 지수입니다. "
                "실제 흥행 성공 확률로 보정된 "
                "점수는 아닙니다."
            )

        except Exception as error:

            st.error(
                f"신규 영화 분석 실패: {error}"
            )
