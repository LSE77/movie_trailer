
"""
Trailer Lab
8개 데이터셋 × 로지스틱 회귀 48개 최적화 조합
실시간 진행 상황 + 최종 모델 저장
"""

import warnings
import hashlib
import os

import joblib
import sklearn
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from logistic_analysis import ROOT, load_experiments, make_model


# ============================================================
# 1. 기본 설정
# ============================================================

OUT = ROOT / "optimized_results"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT / "trained_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTER_CV = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

INNER_CV = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=21
)

# 기존 72.5% 버전에서 사용했던 C 값
C_VALUES = [0.05, 0.5, 2.0]


# ============================================================
# 2. 48개 최적화 조합
# ============================================================

PARAM_GRID = {
    "imputer": [
        SimpleImputer(
            strategy="median",
            add_indicator=False
        ),
        SimpleImputer(
            strategy="median",
            add_indicator=True
        ),
        KNNImputer(
            n_neighbors=3,
            add_indicator=False
        ),
        KNNImputer(
            n_neighbors=3,
            add_indicator=True
        )
    ],

    "scaler": [
        StandardScaler(),
        RobustScaler()
    ],

    "logistic__penalty": [
        "l1",
        "l2"
    ],

    "logistic__C": C_VALUES
}

SEARCH_COMBINATIONS = 48


# ============================================================
# 3. 기존 L1 모델
# ============================================================

def l1_pipeline():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=False
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "logistic",
            LogisticRegression(
                penalty="l1",
                C=0.5,
                solver="liblinear",
                max_iter=3000,
                random_state=42
            )
        )
    ])


# ============================================================
# 4. 최적화 모델
# ============================================================

def optimized_pipeline():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "logistic",
            LogisticRegression(
                solver="liblinear",
                max_iter=3000,
                random_state=42
            )
        )
    ])


# ============================================================
# 5. GridSearchCV
# ============================================================

def create_search():

    return GridSearchCV(
        estimator=optimized_pipeline(),
        param_grid=PARAM_GRID,
        scoring="accuracy",
        cv=INNER_CV,
        n_jobs=1,
        refit=True,
        error_score="raise"
    )


# ============================================================
# 6. 최적 설정 설명
# ============================================================

def describe_params(params):

    return {
        "penalty": params["logistic__penalty"],
        "C": float(params["logistic__C"]),
        "imputer": type(
            params["imputer"]
        ).__name__,
        "add_indicator": bool(
            params["imputer"].add_indicator
        ),
        "scaler": type(
            params["scaler"]
        ).__name__
    }


# ============================================================
# 7. 데이터 검사
# 원본 null이나 영화 행은 변경하지 않음
# ============================================================

def validate_data(X, y, name):

    if len(X) != len(y):
        raise ValueError(
            f"{name}: X와 y의 길이가 다릅니다."
        )

    if X.columns.duplicated().any():
        raise ValueError(
            f"{name}: 중복된 특징명이 있습니다."
        )

    if (
        set(y.unique()) != {0, 1}
        or y.value_counts().min() < 5
    ):
        raise ValueError(
            f"{name}: BEP 클래스별 최소 5편이 필요합니다."
        )

    if np.isinf(
        X.to_numpy(dtype=float)
    ).any():
        raise ValueError(
            f"{name}: 무한대 값이 있습니다."
        )

    empty_features = X.columns[
        X.isna().all()
    ].tolist()

    if empty_features:
        raise ValueError(
            f"{name}: 모든 값이 null인 특징: "
            f"{empty_features}"
        )


def validate_folds(X, y, cv, name):

    for fold, (train_idx, _) in enumerate(
        cv.split(X, y),
        start=1
    ):

        X_train = X.iloc[train_idx]

        empty_features = X_train.columns[
            X_train.isna().all()
        ].tolist()

        if empty_features:
            raise ValueError(
                f"{name} Fold {fold}: "
                f"모두 null인 특징 {empty_features}"
            )


# ============================================================
# 8. 최종 모델 학습
# ============================================================

def train_final_model(exp):

    X = exp["X"]
    y = exp["y"]

    validate_data(X, y, exp["name"])

    validate_folds(
        X,
        y,
        INNER_CV,
        exp["name"]
    )

    search = create_search()
    search.fit(X, y)

    return (
        search.best_estimator_,
        search.best_params_
    )


# ============================================================
# 9. 학습 데이터 변경 감지
# ============================================================

def fingerprint(exp):

    path = ROOT / exp["source"]

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ============================================================
# 10. 진행 상황 전달
# ============================================================

def emit(callback, event_type, **kwargs):

    if callback is not None:

        callback({
            "type": event_type,
            **kwargs
        })


# ============================================================
# 11. 최종 모델 저장
# ============================================================

def save_trained_model(exp, callback=None):

    emit(
        callback,
        "model_start",
        experiment=exp["name"]
    )

    model, params = train_final_model(exp)

    payload = {
        "model": model,
        "features": list(exp["features"]),
        "params": describe_params(params),
        "source": exp["source"],
        "source_sha256": fingerprint(exp),
        "sklearn_version": sklearn.__version__,
        "n_train": len(exp["X"]),
        "class_labels": [
            int(c)
            for c in model.classes_
        ]
    }

    model_path = (
        MODEL_DIR
        / f"{exp['key']}_model.joblib"
    )

    temp_path = model_path.with_suffix(
        ".joblib.tmp"
    )

    joblib.dump(
        payload,
        temp_path
    )

    os.replace(
        temp_path,
        model_path
    )

    emit(
        callback,
        "model_saved",
        experiment=exp["name"],
        path=str(model_path),
        selected=payload["params"]
    )

    return model_path


# ============================================================
# 12. 저장된 모델 불러오기
# 신규 영화 예측에서만 사용
# ============================================================

def load_trained_model(exp):

    model_path = (
        MODEL_DIR
        / f"{exp['key']}_model.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "저장된 모델이 없습니다. "
            "먼저 전체 실험을 실행하세요."
        )

    # 프로젝트 내부의 신뢰할 수 있는
    # 모델 파일만 불러와야 합니다.
    payload = joblib.load(
        model_path
    )

    if payload.get("features") != list(
        exp["features"]
    ):
        raise ValueError(
            "학습 특징 목록이나 순서가 변경되었습니다."
        )

    if payload.get("source_sha256") != fingerprint(exp):
        raise ValueError(
            "학습 엑셀 내용이 변경되었습니다. "
            "전체 실험을 다시 실행하세요."
        )

    if (
        payload.get("sklearn_version")
        != sklearn.__version__
    ):
        raise ValueError(
            "scikit-learn 버전이 변경되었습니다. "
            "모델을 다시 학습하세요."
        )

    if payload.get("class_labels") != [0, 1]:
        raise ValueError(
            "저장된 모델의 클래스 구성이 잘못되었습니다."
        )

    return payload


# ============================================================
# 13. 데이터셋 하나의 5-Fold 평가
# ============================================================

def evaluate_experiment(
    exp,
    progress_callback=None,
    experiment_index=0,
    total_experiments=8
):

    X = exp["X"]
    y = exp["y"]

    name = exp["name"]
    key = exp["key"]

    validate_data(X, y, name)

    validate_folds(
        X,
        y,
        OUTER_CV,
        name
    )

    methods = [
        "baseline",
        "l1",
        "optimized"
    ]

    probabilities = {
        method: np.full(
            len(y),
            np.nan
        )
        for method in methods
    }

    fold_ids = np.zeros(
        len(y),
        dtype=int
    )

    settings = []

    n_folds = OUTER_CV.n_splits

    # --------------------------------------------------------
    # 외부 5-Fold 교차검증
    # --------------------------------------------------------

    for fold, (train_idx, test_idx) in enumerate(
        OUTER_CV.split(X, y),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]

        fold_ids[test_idx] = fold

        emit(
            progress_callback,
            "fold_start",
            experiment=name,
            fold=fold,
            total_folds=n_folds,
            experiment_index=experiment_index
        )

        # ----------------------------------------------------
        # A. 기존 L2 모델
        # ----------------------------------------------------

        baseline = make_model()

        baseline.fit(
            X_train,
            y_train
        )

        probabilities["baseline"][test_idx] = (
            baseline.predict_proba(
                X_test
            )[:, 1]
        )

        emit(
            progress_callback,
            "stage_complete",
            experiment=name,
            fold=fold,
            stage="기존 L2 모델 완료"
        )

        # ----------------------------------------------------
        # B. L1 정규화 모델
        # ----------------------------------------------------

        l1_model = l1_pipeline()

        l1_model.fit(
            X_train,
            y_train
        )

        probabilities["l1"][test_idx] = (
            l1_model.predict_proba(
                X_test
            )[:, 1]
        )

        emit(
            progress_callback,
            "stage_complete",
            experiment=name,
            fold=fold,
            stage="L1 정규화 모델 완료"
        )

        # ----------------------------------------------------
        # C. 48개 조합 최적화 모델
        # ----------------------------------------------------

        validate_folds(
            X_train,
            y_train,
            INNER_CV,
            f"{name} 외부 Fold {fold}"
        )

        emit(
            progress_callback,
            "stage_complete",
            experiment=name,
            fold=fold,
            stage=(
                "최적화 모델 시작: "
                "48개 설정 × 내부 3-Fold"
            )
        )

        search = create_search()

        search.fit(
            X_train,
            y_train
        )

        probabilities["optimized"][test_idx] = (
            search.predict_proba(
                X_test
            )[:, 1]
        )

        chosen = describe_params(
            search.best_params_
        )

        imputer = (
            search.best_estimator_
            .named_steps["imputer"]
        )

        indicator_count = (
            len(imputer.indicator_.features_)
            if chosen["add_indicator"]
            else 0
        )

        chosen.update({
            "fold": fold,
            "inner_accuracy": float(
                search.best_score_
            ),
            "indicator_features": indicator_count,
            "total_model_features": (
                len(exp["features"])
                + indicator_count
            )
        })

        settings.append(chosen)

        completed_folds = (
            experiment_index * n_folds
            + fold
        )

        total_folds = (
            total_experiments * n_folds
        )

        emit(
            progress_callback,
            "fold_complete",
            experiment=name,
            fold=fold,
            selected=chosen,
            completed_folds=completed_folds,
            total_folds=total_folds,
            progress=completed_folds / total_folds
        )

    # ========================================================
    # 14. 예측 결과 정리
    # ========================================================

    predictions = pd.DataFrame({
        "movie_title": (
            exp["df"]["movie_title"].values
        ),
        "actual": y.to_numpy(),
        "fold": fold_ids
    })

    summary_rows = []

    for method, probability in probabilities.items():

        if not np.isfinite(
            probability
        ).all():

            raise RuntimeError(
                f"{name}: {method} 예측값 생성 실패"
            )

        predicted = (
            probability >= 0.5
        ).astype(int)

        summary_rows.append({
            "experiment": name,
            "model": method,
            "n_movies": len(y),
            "n_features": len(exp["features"]),
            "accuracy": accuracy_score(
                y,
                predicted
            ),
            "precision": precision_score(
                y,
                predicted,
                zero_division=0
            ),
            "recall": recall_score(
                y,
                predicted,
                zero_division=0
            ),
            "f1": f1_score(
                y,
                predicted,
                zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y,
                probability
            )
        })

        predictions[
            f"{method}_prob"
        ] = probability

        predictions[
            f"{method}_predicted"
        ] = predicted

        predictions[
            f"{method}_correct"
        ] = (
            predicted == y.to_numpy()
        )

        confusion = confusion_matrix(
            y,
            predicted,
            labels=[0, 1]
        )

        confusion_df = pd.DataFrame(
            confusion,
            index=[
                "실제 미달",
                "실제 달성"
            ],
            columns=[
                "예측 미달",
                "예측 달성"
            ]
        )

        confusion_df.to_csv(
            OUT / f"{key}_{method}_confusion.csv",
            encoding="utf-8-sig"
        )

    # ========================================================
    # 15. 결과 파일 저장
    # ========================================================

    predictions.to_csv(
        OUT / f"{key}_predictions.csv",
        index=False,
        encoding="utf-8-sig",
        na_rep="null"
    )

    pd.DataFrame(
        settings
    ).to_csv(
        OUT / f"{key}_settings.csv",
        index=False,
        encoding="utf-8-sig",
        na_rep="null"
    )

    missing_df = pd.DataFrame({
        "feature": exp["features"],
        "observed": X.notna().sum().values,
        "missing": X.isna().sum().values,
        "missing_pct": (
            X.isna().mean().values * 100
        )
    })

    missing_df.to_csv(
        OUT / f"{key}_missing.csv",
        index=False,
        encoding="utf-8-sig",
        na_rep="null"
    )

    return summary_rows


# ============================================================
# 16. 전체 8개 데이터셋 분석
# ============================================================

def run_optimization(progress_callback=None):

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
            "학습용 엑셀 8개가 필요합니다. "
            f"현재 {len(experiments)}개입니다."
        )

    all_rows = []

    total_experiments = len(experiments)

    emit(
        progress_callback,
        "all_start",
        total_experiments=total_experiments,
        total_folds=total_experiments * 5
    )

    # --------------------------------------------------------
    # 8개 실험 순차 실행
    # --------------------------------------------------------

    for i, exp in enumerate(experiments):

        emit(
            progress_callback,
            "experiment_start",
            experiment=exp["name"],
            experiment_index=i,
            n_movies=len(exp["X"]),
            n_features=len(exp["features"]),
            missing=int(
                exp["X"].isna().sum().sum()
            )
        )

        rows = evaluate_experiment(
            exp,
            progress_callback=progress_callback,
            experiment_index=i,
            total_experiments=total_experiments
        )

        all_rows.extend(rows)

        # 최종 모델은 전체 영화 40편으로 학습
        # 이후 신규 영화 예측에서 재학습하지 않음
        save_trained_model(
            exp,
            callback=progress_callback
        )

        emit(
            progress_callback,
            "experiment_complete",
            experiment=exp["name"],
            completed_experiments=i + 1,
            total_experiments=total_experiments,
            rows=rows
        )

    # --------------------------------------------------------
    # 전체 성능표 저장
    # --------------------------------------------------------

    results = pd.DataFrame(
        all_rows
    )

    results.to_csv(
        OUT / "optimization_comparison.csv",
        index=False,
        encoding="utf-8-sig",
        na_rep="null"
    )

    emit(
        progress_callback,
        "all_complete",
        results=results
    )

    return results


# ============================================================
# 17. Python에서 직접 실행
# ============================================================

if __name__ == "__main__":

    with warnings.catch_warnings():

        warnings.filterwarnings(
            "ignore",
            category=FutureWarning
        )

        def print_progress(event):

            print(
                event["type"],
                event.get("experiment", ""),
                event.get("fold", "")
            )

        run_optimization(
            progress_callback=print_progress
        )
