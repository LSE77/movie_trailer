
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# 1. 경로 및 기본 설정
# ============================================================

ROOT = Path(__file__).resolve().parent

TRAIN_FILE = (
    ROOT / "master_train_05_25개_장르와개봉.xlsx"
)

OUT = ROOT / "integrated_results"

IDS = [
    "movie_id",
    "movie_code",
    "movie_title"
]


# ============================================================
# 2. 통합 데이터 불러오기
# ============================================================

def read_training():

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"학습 엑셀을 찾을 수 없습니다: {TRAIN_FILE}"
        )

    raw = pd.read_excel(
        TRAIN_FILE,
        sheet_name="학습데이터",
        na_values=["null", "NULL", ""],
        dtype={"movie_code": "string"}
    )

    info = pd.read_excel(
        TRAIN_FILE,
        sheet_name="변수설명"
    )

    # 실제 엑셀의 25개 특징을 자동으로 가져옴
    features = (
        info["입력 변수"]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    if (
        len(features) != 25
        or len(set(features)) != 25
    ):
        raise ValueError(
            "변수설명 시트에 중복되지 않는 "
            "25개 변수가 필요합니다."
        )

    expected = IDS + features + ["bep_label"]

    if raw.columns.tolist() != expected:
        raise ValueError(
            "학습데이터 열과 변수설명 시트의 "
            "입력 변수 순서가 다릅니다."
        )

    if (
        len(raw) != 40
        or raw.movie_code.isna().any()
        or raw.movie_code.nunique() != 40
    ):
        raise ValueError(
            "중복 없는 영화 40편이 필요합니다."
        )

    if (
        raw.movie_id.isna().any()
        or set(raw.movie_id) != set(range(1, 41))
    ):
        raise ValueError(
            "movie_id는 1~40이어야 합니다."
        )

    # Who + When + Trailer + 온라인 반응
    # + 시장/장르 데이터 통합
    X = raw[features].apply(
        pd.to_numeric,
        errors="raise"
    )

    # 실제 BEP 결과
    y = pd.to_numeric(
        raw["bep_label"],
        errors="raise"
    ).astype(int)

    if y.value_counts().to_dict() != {
        0: 20,
        1: 20
    }:
        raise ValueError(
            "bep_label은 달성·미달 "
            "각각 20편이어야 합니다."
        )

    if np.isinf(
        X.to_numpy(dtype=float)
    ).any():
        raise ValueError(
            "무한대 특징값이 있습니다."
        )

    return raw, info, features, X, y


# ============================================================
# 3. 통합 로지스틱 회귀 모델
# ============================================================

def make_model():

    return Pipeline([

        # 결측값 처리
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        # 특징값 표준화
        (
            "scaler",
            StandardScaler()
        ),

        # 로지스틱 회귀
        (
            "logistic",
            LogisticRegression(
                C=0.5,
                solver="lbfgs",
                max_iter=3000,
                random_state=42
            )
        )

    ])


# ============================================================
# 4. Stratified 5-Fold 학습
# ============================================================

def run_analysis():

    raw, info, features, X, y = read_training()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # 각 영화의 검증 예측 결과 저장
    probs = np.full(
        len(y),
        np.nan
    )

    fold_ids = np.zeros(
        len(y),
        dtype=int
    )

    fold_rows = []

    for fold, (train_ix, test_ix) in enumerate(
        cv.split(X, y),
        1
    ):

        X_train = X.iloc[train_ix]
        X_test = X.iloc[test_ix]

        y_train = y.iloc[train_ix]
        y_test = y.iloc[test_ix]

        # 학습 Fold에 관측값이 전혀 없는 변수 확인
        empty_features = (
            X_train.columns[
                X_train.isna().all()
            ].tolist()
        )

        if empty_features:
            raise ValueError(
                f"Fold {fold}에 관측값이 "
                f"전혀 없는 변수: {empty_features}"
            )

        model = make_model()

        # 결측값 대체 및 표준화는
        # 학습 Fold에서만 fit됨
        model.fit(
            X_train,
            y_train
        )

        # 평가 Fold 예측
        prob = model.predict_proba(
            X_test
        )[:, 1]

        pred = (
            prob >= 0.5
        ).astype(int)

        probs[test_ix] = prob
        fold_ids[test_ix] = fold

        fold_rows.append({

            "fold": fold,
            "train_n": len(train_ix),
            "test_n": len(test_ix),

            "accuracy": accuracy_score(
                y_test, pred
            ),

            "precision": precision_score(
                y_test,
                pred,
                zero_division=0
            ),

            "recall": recall_score(
                y_test,
                pred,
                zero_division=0
            ),

            "f1": f1_score(
                y_test,
                pred,
                zero_division=0
            ),

            "roc_auc": roc_auc_score(
                y_test, prob
            )
        })

    # ========================================================
    # 5. 전체 교차검증 결과
    # ========================================================

    pred = (
        probs >= 0.5
    ).astype(int)

    summary = {

        "n_movies": len(y),
        "n_features": len(features),

        "observed_cells": int(
            X.notna().sum().sum()
        ),

        "missing_cells": int(
            X.isna().sum().sum()
        ),

        "accuracy": accuracy_score(
            y, pred
        ),

        "precision": precision_score(
            y,
            pred,
            zero_division=0
        ),

        "recall": recall_score(
            y,
            pred,
            zero_division=0
        ),

        "f1": f1_score(
            y,
            pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y, probs
        )
    }

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(
        [summary]
    ).to_csv(
        OUT / "summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 6. 영화별 검증 예측
    # ========================================================

    prediction_table = raw[IDS].copy()

    prediction_table["fold"] = fold_ids

    prediction_table["actual"] = y.to_numpy()

    prediction_table["predicted"] = pred

    prediction_table["score"] = probs

    prediction_table["correct"] = (
        pred == y.to_numpy()
    )

    prediction_table.to_csv(
        OUT / "movie_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Fold별 결과
    pd.DataFrame(
        fold_rows
    ).to_csv(
        OUT / "fold_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 7. 혼동행렬
    # ========================================================

    matrix = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    )

    pd.DataFrame(
        matrix,
        index=[
            "실제 미달",
            "실제 달성"
        ],
        columns=[
            "예측 미달",
            "예측 달성"
        ]
    ).to_csv(
        OUT / "confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    # ========================================================
    # 8. 변수별 결측 현황
    # ========================================================

    missing = pd.DataFrame({

        "feature": features,

        "observed": (
            X.notna().sum().to_numpy()
        ),

        "missing": (
            X.isna().sum().to_numpy()
        ),

        "missing_pct": (
            100 * X.isna().mean()
        ).round(2).to_numpy()

    })

    missing.to_csv(
        OUT / "missing_report.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 9. 전체 40편으로 최종 모델 학습
    # ========================================================

    final_model = make_model()

    final_model.fit(
        X, y
    )

    coefficients = (
        final_model
        .named_steps["logistic"]
        .coef_
        .ravel()
    )

    coef_df = pd.DataFrame({

        "feature": features,

        "coefficient": coefficients,

        "odds_ratio": np.exp(
            coefficients
        )

    })

    coef_df.to_csv(
        OUT / "coefficients.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 10. 결과 출력
    # ========================================================

    print(
        "\n통합 모델: 영화 40편 × 특징 25개"
    )

    print(
        "검증: Stratified 5-Fold"
    )

    for key, val in summary.items():

        if isinstance(val, float):
            print(
                f"{key}: {val:.4f}"
            )
        else:
            print(
                f"{key}: {val}"
            )

    print(
        "\n결과 폴더:", OUT
    )

    print(
        "주의: 기존 40편에 대한 "
        "교차검증 성능입니다."
    )

    return summary


if __name__ == "__main__":
    run_analysis()
