
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent


# 기존 기본 L2 로지스틱 회귀
def make_model():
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
                penalty="l2",
                C=0.5,
                solver="lbfgs",
                max_iter=3000,
                random_state=42
            )
        )
    ])


# 학습 데이터 8개 자동 불러오기
def load_experiments():

    experiments = []

    files = sorted(
        ROOT.glob("master_train_*.xlsx")
    )

    if len(files) != 8:
        raise ValueError(
            f"학습용 엑셀은 8개가 필요합니다. "
            f"현재 {len(files)}개입니다."
        )

    for path in files:

        df = pd.read_excel(
            path,
            sheet_name="학습데이터",
            na_values=["null", "NULL", ""],
            dtype={"movie_code": "string"}
        )

        description = pd.read_excel(
            path,
            sheet_name="변수설명"
        )

        if "입력 변수" not in description.columns:
            raise ValueError(
                f"{path.name}: 입력 변수 열이 없습니다."
            )

        features = (
            description["입력 변수"]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

        if not features or len(features) != len(set(features)):
            raise ValueError(
                f"{path.name}: 특징 목록 오류"
            )

        required = [
            "movie_id",
            "movie_code",
            "movie_title"
        ] + features + ["bep_label"]

        if df.columns.tolist() != required:
            raise ValueError(
                f"{path.name}: "
                "학습데이터 열과 변수설명이 일치하지 않습니다."
            )

        X = df[features].apply(
            pd.to_numeric,
            errors="raise"
        )

        y = pd.to_numeric(
            df["bep_label"],
            errors="raise"
        ).astype(int)

        if len(df) != 40:
            raise ValueError(
                f"{path.name}: "
                f"영화 40편이 아닌 {len(df)}편입니다."
            )

        if set(y.unique()) != {0, 1}:
            raise ValueError(
                f"{path.name}: BEP 라벨 오류"
            )

        if np.isinf(
            X.to_numpy(dtype=float)
        ).any():
            raise ValueError(
                f"{path.name}: 무한대 값이 있습니다."
            )

        experiments.append({
            "key": path.stem,
            "name": path.stem,
            "source": path.name,
            "kind": "학습 엑셀",
            "df": df,
            "features": features,
            "X": X,
            "y": y
        })

    return experiments


if __name__ == "__main__":

    experiments = load_experiments()

    for exp in experiments:
        print(
            exp["name"],
            "| 영화:", len(exp["X"]),
            "| 특징:", len(exp["features"]),
            "| null:", int(
                exp["X"].isna().sum().sum()
            )
        )
