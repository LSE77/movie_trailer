
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

from logistic_analysis import (
    read_training,
    make_model,
    run_analysis,
    OUT
)


# ============================================================
# 1. 화면 설정
# ============================================================

st.set_page_config(
    page_title="Trailer Lab | 통합 흥행 분석",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #191919;
    color: #ECECEC;
}

[data-testid="stSidebar"] {
    background: #202020;
}

div[data-testid="stMetric"] {
    background: #262626;
    border: 1px solid #444444;
    border-radius: 12px;
    padding: 12px;
}

.block-container {
    max-width: 1400px;
    padding-top: 1.6rem;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. 결과 파일 읽기
# ============================================================

@st.cache_data(show_spinner=False)
def load_table(filename, stamp):

    return pd.read_csv(
        filename,
        encoding="utf-8-sig"
    )


def result(filename):

    path = OUT / filename

    if path.exists():

        return load_table(
            str(path),
            path.stat().st_mtime_ns
        )

    return None


def require_results():

    summary = result("summary.csv")

    if summary is None:

        st.info(
            "왼쪽의 '통합 모델 학습·평가' "
            "버튼을 먼저 누르세요."
        )

        st.stop()

    return summary.iloc[0]


def download(df, filename):

    st.download_button(
        "CSV 다운로드",
        df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv"
    )


# ============================================================
# 3. 신규 영화 업로드 파일 읽기
# ============================================================

def uploaded_table(uploaded):

    content = uploaded.getvalue()

    if uploaded.name.lower().endswith(".csv"):

        for encoding in [
            "utf-8-sig",
            "cp949"
        ]:

            try:

                return pd.read_csv(
                    BytesIO(content),
                    encoding=encoding,
                    na_values=[
                        "null",
                        "NULL",
                        ""
                    ],
                    dtype={
                        "movie_code": "string"
                    }
                )

            except UnicodeDecodeError:
                continue

        raise ValueError(
            "UTF-8 또는 CP949 CSV 파일이어야 합니다."
        )

    # XLSX 파일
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
        ],
        dtype={
            "movie_code": "string"
        }
    )


# ============================================================
# 4. 신규 영화 특징값 검증 및 정렬
# ============================================================

def prepare_new(df, features, training):

    data = df.copy()

    data.columns = (
        data.columns.astype(str).str.strip()
    )

    if data.columns.duplicated().any():

        raise ValueError(
            "중복된 열 이름이 있습니다."
        )

    if len(data) != 3:

        raise ValueError(
            f"영화 3편(3행)이 필요합니다. "
            f"현재 {len(data)}행입니다."
        )

    if "movie_title" not in data.columns:

        raise ValueError(
            "movie_title 열이 필요합니다."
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
            "서로 다른 영화 제목 3개가 필요합니다."
        )

    # 기존 40편과 중복 확인
    previous_names = set(
        training["movie_title"]
        .astype(str)
        .str.strip()
    )

    if any(
        name in previous_names
        for name in names
    ):

        raise ValueError(
            "기존 40편에 포함된 영화가 있습니다."
        )

    # 영화 코드가 있으면 추가 검증
    if "movie_code" in data.columns:

        codes = (
            data["movie_code"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        previous_codes = set(
            training["movie_code"]
            .astype(str)
            .str.strip()
        )

        if (
            codes.duplicated().any()
            or any(
                code in previous_codes
                for code in codes
            )
        ):

            raise ValueError(
                "영화 코드가 중복되거나 "
                "기존 학습 영화와 같습니다."
            )

    # 파일에 없는 특징 컬럼 확인
    absent_columns = [
        feature
        for feature in features
        if feature not in data.columns
    ]

    # 없는 특징 컬럼은 결측값으로 생성
    for feature in absent_columns:
        data[feature] = np.nan

    # 엑셀 학습표의 변수 순서로 정렬
    X_new = data[features].copy()

    for feature in features:

        if (
            X_new[feature].dtype == object
            or str(X_new[feature].dtype).startswith("string")
        ):

            X_new[feature] = (
                X_new[feature]
                .astype("string")
                .str.replace(
                    ",",
                    "",
                    regex=False
                )
            )

        X_new[feature] = pd.to_numeric(
            X_new[feature],
            errors="raise"
        )

    if np.isinf(
        X_new.to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "무한대 입력값은 사용할 수 없습니다."
        )

    if X_new.isna().all(axis=1).any():

        raise ValueError(
            "특징값이 전부 비어 있는 영화가 있습니다."
        )

    return names, X_new, absent_columns


# ============================================================
# 5. 사이드바
# ============================================================

st.sidebar.title("🎬 Trailer Lab")

st.sidebar.caption(
    "빅데이터 프로그래밍 10조"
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

# 모델은 하나만 실행
if st.sidebar.button(
    "▶ 통합 모델 학습·평가",
    use_container_width=True,
    type="primary"
):

    try:

        with st.spinner(
            "25개 변수 통합 모델 5-Fold 실행 중..."
        ):

            stats = run_analysis()

        st.cache_data.clear()

        st.sidebar.success(
            f"완료! 정확도 {stats['accuracy']:.1%}"
        )

    except Exception as error:

        st.sidebar.error(
            str(error)
        )


# ============================================================
# 6. 공통 헤더
# ============================================================

st.title("🎬 Trailer Lab")

st.caption(
    "Who + When + Trailer + 온라인 반응 + "
    "시장·장르 → 단일 로지스틱 회귀"
)

st.divider()


# ============================================================
# 7. 프로젝트 개요
# ============================================================

if menu == "프로젝트 개요":

    st.header("프로젝트 개요")

    st.write(
        "영화 40편의 다섯 영역에서 추출한 "
        "25개 수치형 특징을 하나로 통합해 "
        "손익분기점(BEP) 달성 여부를 분류합니다."
    )

    a, b, c = st.columns(3)

    a.metric("학습 영화", "40편")
    b.metric("통합 변수", "25개")
    c.metric("모델", "로지스틱 회귀 1개")

    st.write(
        "달성 20편 · 미달 20편 / "
        "액션 20편 · 로맨스 20편"
    )

    summary = result("summary.csv")

    if summary is not None:

        row = summary.iloc[0]

        a, b, c = st.columns(3)

        a.metric(
            "5-Fold Accuracy",
            f"{row['accuracy']:.1%}"
        )

        b.metric(
            "F1",
            f"{row['f1']:.3f}"
        )

        c.metric(
            "ROC-AUC",
            f"{row['roc_auc']:.3f}"
        )

    st.warning(
        "일부 변수는 결측이 많고, 영화 선정 기간과 "
        "T-7 자료 공개 시점도 최종 검증이 필요합니다."
    )


# ============================================================
# 8. 분석 파이프라인
# ============================================================

elif menu == "분석 파이프라인":

    st.header("분석 파이프라인")

    steps = [

        (
            "1. 원본 수집",
            "Who · When · Trailer · 온라인 반응 · 시장/장르"
        ),

        (
            "2. 영화별 결합",
            "KOBIS 코드로 영화 40편 연결"
        ),

        (
            "3. 단일 학습표",
            "25개 X 특징 + BEP 달성 라벨 y"
        ),

        (
            "4. 5-Fold 분할",
            "매회 학습 32편 · 평가 8편"
        ),

        (
            "5. Fold 내부 전처리",
            "학습 Fold 중앙값 대체 → 표준화"
        ),

        (
            "6. 통합 로지스틱 회귀",
            "L2 정규화 · C=0.5"
        ),

        (
            "7. 모델 검증",
            "Accuracy · Precision · Recall · F1 · ROC-AUC"
        ),

        (
            "8. 전체 40편 재학습",
            "신규 영화에 적용할 최종 모델"
        ),

        (
            "9. 신규 영화 업로드",
            "새 영화 3편 → BEP 분류 결과"
        )
    ]

    for i, (name, description) in enumerate(steps):

        with st.container(border=True):

            st.markdown(
                f"**{name}**"
            )

            st.caption(
                description
            )

        if i < len(steps) - 1:
            st.markdown("↓")

    st.info(
        "25개 변수를 동시에 입력하는 모델 하나를 "
        "5-Fold로 검증합니다. "
        "서로 다른 5개 모델을 비교하지 않습니다."
    )


# ============================================================
# 9. 데이터 관리
# ============================================================

elif menu == "데이터 관리":

    st.header("통합 데이터 관리")

    try:

        raw, info, features, X, y = (
            read_training()
        )

    except Exception as error:

        st.error(
            str(error)
        )

        st.stop()

    a, b, c = st.columns(3)

    a.metric(
        "영화",
        len(raw)
    )

    b.metric(
        "특징",
        len(features)
    )

    c.metric(
        "결측 칸",
        int(X.isna().sum().sum())
    )

    tabs = st.tabs([
        "영화별 데이터",
        "변수 설명",
        "결측 현황"
    ])

    with tabs[0]:

        st.dataframe(
            raw,
            use_container_width=True,
            hide_index=True
        )

        download(
            raw,
            "integrated_training.csv"
        )

    with tabs[1]:

        st.dataframe(
            info,
            use_container_width=True,
            hide_index=True
        )

    with tabs[2]:

        missing = pd.DataFrame({

            "feature": features,

            "observed": (
                X.notna().sum().values
            ),

            "missing": (
                X.isna().sum().values
            ),

            "missing_pct": (
                X.isna().mean().values * 100
            )

        })

        st.dataframe(
            missing,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            missing.set_index("feature")[
                "missing_pct"
            ]
        )


# ============================================================
# 10. 모델 결과표
# ============================================================

elif menu == "모델 결과표":

    st.header("통합 모델 5-Fold 결과")

    row = require_results()

    a, b, c = st.columns(3)

    a.metric(
        "Accuracy",
        f"{row['accuracy']:.1%}"
    )

    b.metric(
        "F1-score",
        f"{row['f1']:.3f}"
    )

    c.metric(
        "ROC-AUC",
        f"{row['roc_auc']:.3f}"
    )

    st.subheader("전체 평가 결과")

    st.dataframe(
        pd.DataFrame([row]),
        hide_index=True,
        use_container_width=True
    )

    folds = result(
        "fold_metrics.csv"
    )

    st.subheader("Fold별 성능")

    st.dataframe(
        folds,
        use_container_width=True,
        hide_index=True
    )

    st.line_chart(
        folds.set_index("fold")[
            [
                "accuracy",
                "f1",
                "roc_auc"
            ]
        ]
    )

    download(
        folds,
        "fold_metrics.csv"
    )


# ============================================================
# 11. 종합 결과 해석
# ============================================================

elif menu == "종합 결과 해석":

    st.header("종합 결과 해석")

    row = require_results()

    st.write(
        f"**40편·25개 특징** 통합 로지스틱 회귀의 "
        f"5-Fold 교차검증 정확도는 "
        f"**{row['accuracy']:.1%}**, "
        f"F1은 **{row['f1']:.3f}**, "
        f"ROC-AUC는 **{row['roc_auc']:.3f}**입니다."
    )

    predictions = result(
        "movie_predictions.csv"
    )

    cm = result(
        "confusion_matrix.csv"
    )

    # --------------------------------------------------------
    # 혼동행렬
    # --------------------------------------------------------

    st.subheader("혼동행렬")

    st.dataframe(
        cm,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # 영화별 예측 및 오분류
    # --------------------------------------------------------

    st.subheader(
        "영화별 예측과 오분류"
    )

    filter_mode = st.radio(
        "보기",
        [
            "전체",
            "오분류만"
        ],
        horizontal=True
    )

    if filter_mode == "전체":

        shown = predictions

    else:

        shown = predictions[
            predictions["correct"] == False
        ]

    st.dataframe(
        shown,
        use_container_width=True,
        hide_index=True
    )

    download(
        shown,
        "selected_movie_predictions.csv"
    )

    # --------------------------------------------------------
    # 회귀계수 및 오즈비
    # --------------------------------------------------------

    st.subheader(
        "회귀계수와 오즈비"
    )

    coefficients = result(
        "coefficients.csv"
    )

    coefficients = coefficients.sort_values(
        "coefficient"
    )

    st.dataframe(
        coefficients,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        coefficients.set_index("feature")[
            "coefficient"
        ]
    )

    # --------------------------------------------------------
    # 결측값
    # --------------------------------------------------------

    st.subheader(
        "결측 현황"
    )

    missing = result(
        "missing_report.csv"
    )

    missing = missing.sort_values(
        "missing_pct",
        ascending=False
    )

    st.dataframe(
        missing,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "회귀계수는 전체 데이터에 재학습한 "
        "설명용 모델의 계수이며 인과관계가 아닙니다. "
        "높은 결측률과 데이터 공개 시점도 "
        "함께 해석해야 합니다."
    )

    # --------------------------------------------------------
    # 최종 결론
    # --------------------------------------------------------

    conclusion = (

        "40편의 Who·When·Trailer·온라인 반응·"
        "시장/장르 데이터를 25개 특징으로 통합하여 "
        "단일 로지스틱 회귀 모델을 구축하였다. "

        f"5-Fold 교차검증에서 "
        f"Accuracy {row['accuracy']:.1%}, "
        f"F1 {row['f1']:.3f}, "
        f"ROC-AUC {row['roc_auc']:.3f}를 얻었다. "

        "특징별 결측과 작은 표본, 데이터 공개 시점에 "
        "관한 한계가 있으므로 외부 영화에 대한 "
        "성능은 별도로 검증해야 한다."

    )

    st.text_area(
        "최종 보고서용 결론",
        conclusion,
        height=130
    )


# ============================================================
# 12. 신규 영화 3편 시연
# ============================================================

elif menu == "신규 영화 시연":

    st.header("신규 영화 3편 시연")

    st.write(
        "25개 특징값을 담은 CSV 또는 XLSX 파일을 "
        "업로드하면, 기존 40편으로 학습한 "
        "통합 모델이 결과를 표시합니다."
    )

    try:

        raw, info, features, X_train, y_train = (
            read_training()
        )

    except Exception as error:

        st.error(
            str(error)
        )

        st.stop()

    # --------------------------------------------------------
    # STEP 1. 업로드 양식 제공
    # --------------------------------------------------------

    st.subheader(
        "1. 업로드 양식"
    )

    template = pd.DataFrame({

        "movie_title": [
            "영화 A",
            "영화 B",
            "영화 C"
        ]

    })

    for feature in features:
        template[feature] = np.nan

    st.download_button(
        "25개 특징 양식 CSV 다운로드",
        template.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="new_movies_3_template.csv",
        mime="text/csv"
    )

    with st.expander(
        "25개 변수명·단위·계산법"
    ):

        st.dataframe(
            info,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # STEP 2. 신규 영화 파일 업로드
    # --------------------------------------------------------

    st.subheader(
        "2. CSV / XLSX 업로드"
    )

    upload = st.file_uploader(
        "영화 3편이 들어 있는 파일을 선택하세요",
        type=["csv", "xlsx"]
    )

    if upload is None:
        st.stop()

    try:

        incoming = uploaded_table(
            upload
        )

        names, X_new, absent = prepare_new(
            incoming,
            features,
            raw
        )

    except Exception as error:

        st.error(
            f"업로드 파일을 확인하세요: {error}"
        )

        st.stop()

    st.success(
        f"{len(names)}편 데이터 확인 완료"
    )

    st.dataframe(
        incoming,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------------
    # STEP 3. 데이터 확보 현황
    # --------------------------------------------------------

    coverage = pd.DataFrame({

        "영화": names.values,

        "관측값": (
            X_new.notna().sum(axis=1).values
        ),

        "결측값": (
            X_new.isna().sum(axis=1).values
        )

    })

    st.subheader(
        "데이터 확보 현황"
    )

    st.dataframe(
        coverage,
        use_container_width=True,
        hide_index=True
    )

    if absent:

        st.warning(
            f"파일에 없는 특징 열 {len(absent)}개를 "
            f"결측 처리합니다: {', '.join(absent)}"
        )

    if (
        X_new.isna().mean(axis=1) >= 0.5
    ).any():

        st.warning(
            "특징의 절반 이상이 결측인 영화가 있습니다. "
            "예측에 중앙값 대체의 영향이 큽니다."
        )

    # --------------------------------------------------------
    # STEP 4. 통합 모델 신규 예측
    # --------------------------------------------------------

    st.subheader(
        "3. 통합 모델로 분류"
    )

    if st.button(
        "▶ 신규 영화 3편 분석",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "기존 40편 전체로 학습해 분류 중..."
        ):

            model = make_model()

            model.fit(
                X_train,
                y_train
            )

            probabilities = model.predict_proba(
                X_new
            )[:, 1]

        labels = (
            probabilities >= 0.5
        ).astype(int)

        report = pd.DataFrame({

            "movie_title": names.values,

            "input_count": (
                X_new.notna().sum(axis=1).values
            ),

            "missing_count": (
                X_new.isna().sum(axis=1).values
            ),

            "predicted": np.where(
                labels == 1,
                "달성",
                "미달"
            ),

            "model_score": probabilities

        })

        # 실제 정답이 업로드 파일에 있는 경우
        if "bep_label" in incoming.columns:

            actual = pd.to_numeric(
                incoming["bep_label"],
                errors="coerce"
            )

            if (
                actual.notna().all()
                and actual.isin([0, 1]).all()
            ):

                report["actual"] = np.where(
                    actual.to_numpy() == 1,
                    "달성",
                    "미달"
                )

                report["correct"] = (
                    actual.to_numpy() == labels
                )

        # 마지막 결과 임시 저장
        st.session_state[
            "new_predictions"
        ] = report

        st.session_state[
            "new_predictions_source"
        ] = (
            upload.name,
            names.tolist()
        )

    # --------------------------------------------------------
    # STEP 5. 결과 표시
    # --------------------------------------------------------

    report = st.session_state.get(
        "new_predictions"
    )

    source = st.session_state.get(
        "new_predictions_source"
    )

    if (
        report is not None
        and source == (
            upload.name,
            names.tolist()
        )
    ):

        st.subheader(
            "4. 신규 영화 결과표"
        )

        st.dataframe(
            report,
            use_container_width=True,
            hide_index=True
        )

        for _, row in report.iterrows():

            with st.container(border=True):

                st.markdown(
                    f"**{row['movie_title']}** · "
                    f"모델 분류: **{row['predicted']}** · "
                    f"점수 **{row['model_score']:.1%}**"
                )

                st.progress(
                    float(row["model_score"])
                )

        st.bar_chart(
            report.set_index("movie_title")[
                "model_score"
            ]
        )

        download(
            report,
            "new_movies_predictions.csv"
        )

        st.info(
            "모델 점수는 실제 흥행 성공 확률로 "
            "보정·검증된 값이 아닙니다. "
            "새 영화는 학습에 사용하지 않았습니다."
        )
