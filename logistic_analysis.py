
"""각 학습 엑셀을 독립 실험으로 평가하고, 선택적으로 comparison.csv를 영상 전용 실험으로 평가."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'experiment_results'
VIDEO_FEATURES = ['cuts_per_minute', 'dark_frame_ratio_pct', 'mean_text_area_ratio_pct']

def make_model():
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('logistic', LogisticRegression(penalty='l2', C=0.5, solver='lbfgs', max_iter=3000, random_state=42))
    ])

def load_experiments():
    experiments = []
    for path in sorted(ROOT.glob('master_train_*.xlsx')):
        df = pd.read_excel(path, sheet_name='학습데이터', na_values=['null', 'NULL', ''], dtype={'movie_code': 'string'})
        description = pd.read_excel(path, sheet_name='변수설명')
        if '입력 변수' not in description.columns:
            raise ValueError(f'{path.name}: 변수설명 시트에 입력 변수 열이 없습니다.')
        features = description['입력 변수'].dropna().astype(str).str.strip().tolist()
        if not features or len(features) != len(set(features)):
            raise ValueError(f'{path.name}: 입력 변수 목록이 비었거나 중복됩니다.')
        required = ['movie_id', 'movie_code', 'movie_title'] + features + ['bep_label']
        if df.columns.tolist() != required:
            raise ValueError(f'{path.name}: 학습 데이터의 열 구성이 변수설명과 일치하지 않습니다.')
        X = df[features].apply(pd.to_numeric, errors='raise')
        y = pd.to_numeric(df['bep_label'], errors='raise').astype(int)
        if df['movie_code'].isna().any() or df['movie_code'].duplicated().any():
            raise ValueError(f'{path.name}: 영화 코드가 비어 있거나 중복됩니다.')
        experiments.append(dict(key=path.stem, name=path.stem, source=path.name,
            kind='학습 엑셀', df=df, features=features, X=X, y=y))

    # 제공된 별도 영상 CSV를 독립적인 여섯 번째 실험으로 선택적 포함
    video_path = ROOT / 'comparison.csv'
    if video_path.exists():
        video = pd.read_csv(video_path, encoding='utf-8-sig')
        needed = VIDEO_FEATURES + ['movie_title', 'outcome']
        if not set(needed).issubset(video.columns):
            raise ValueError('comparison.csv에 필요한 영상 변수 / outcome 열이 없습니다.')
        X = video[VIDEO_FEATURES].apply(pd.to_numeric, errors='raise')
        label = video['outcome'].astype(str).str.strip().map({'달성':1, '미달':0})
        if label.isna().any():
            raise ValueError('comparison.csv outcome은 달성/미달만 가능합니다.')
        video = video.copy()
        video['bep_label'] = label.astype(int)
        experiments.insert(0, dict(key='video_only_comparison', name='영상 3개 변수 (별도 CSV)',
            source=video_path.name, kind='별도 CSV (표본 차이)', df=video,
            features=VIDEO_FEATURES, X=X, y=video['bep_label']))

    if not experiments:
        raise FileNotFoundError('master_train_*.xlsx 또는 comparison.csv가 없습니다.')
    return experiments

def evaluate(exp):
    X, y = exp['X'], exp['y']
    if len(X) < 10 or set(y.unique()) != {0, 1} or y.value_counts().min() < 5:
        raise ValueError(f"{exp['name']}: 5-Fold를 위한 각 클래스 최소 5편이 필요합니다.")
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError(f"{exp['name']}: 무한대 값이 있습니다.")
    if X.isna().all().any():
        raise ValueError(f"{exp['name']}: 모든 값이 결측인 특징이 있습니다.")

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = np.full(len(y), np.nan)
    fold_ids = np.zeros(len(y), dtype=int)
    folds = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), 1):
        if X.iloc[train_idx].isna().all().any():
            raise ValueError(f"{exp['name']} Fold {fold}: 학습 데이터에 모든 값이 결측인 특징이 있습니다.")
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        prob = model.predict_proba(X.iloc[test_idx])[:, 1]
        pred = (prob >= 0.5).astype(int)
        actual = y.iloc[test_idx]
        scores[test_idx] = prob
        fold_ids[test_idx] = fold
        folds.append(dict(fold=fold, train_n=len(train_idx), test_n=len(test_idx),
            accuracy=accuracy_score(actual, pred), precision=precision_score(actual, pred, zero_division=0),
            recall=recall_score(actual, pred, zero_division=0), f1=f1_score(actual, pred, zero_division=0),
            roc_auc=roc_auc_score(actual, prob)))

    pred = (scores >= 0.5).astype(int)
    key = re.sub(r'[^\w가-힣-]+', '_', exp['key'])
    target = OUT / key
    target.mkdir(parents=True, exist_ok=True)
    summary = dict(model=key, display_name=exp['name'], source_file=exp['source'], source_type=exp['kind'],
        n_movies=len(y), n_features=len(exp['features']), observed_cells=int(X.notna().sum().sum()),
        missing_cells=int(X.isna().sum().sum()), accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0), roc_auc=roc_auc_score(y, scores))
    df = exp['df']
    info_cols = [c for c in ['movie_id', 'movie_code', 'movie_title'] if c in df.columns]
    predictions = df[info_cols].copy()
    predictions['fold'] = fold_ids
    predictions['actual'] = y.to_numpy()
    predictions['predicted'] = pred
    predictions['probability_bep_1'] = scores
    predictions['correct'] = y.to_numpy() == pred
    predictions.to_csv(target/'movie_predictions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(folds).to_csv(target/'fold_metrics.csv', index=False, encoding='utf-8-sig')
    cm = confusion_matrix(y, pred, labels=[0, 1])
    pd.DataFrame(cm, index=['실제 미달', '실제 달성'], columns=['예측 미달', '예측 달성']).to_csv(
        target/'confusion_matrix.csv', encoding='utf-8-sig')
    pd.DataFrame({'feature':exp['features'], 'observed':X.notna().sum().to_numpy(),
        'missing':X.isna().sum().to_numpy(), 'missing_pct':X.isna().mean().to_numpy()*100}).to_csv(
        target/'missing_report.csv', index=False, encoding='utf-8-sig')
    final_model = make_model()
    final_model.fit(X, y)
    coeffs = final_model.named_steps['logistic'].coef_.ravel()
    pd.DataFrame({'feature':exp['features'], 'coefficient':coeffs,
        'odds_ratio':np.exp(coeffs)}).to_csv(target/'coefficients.csv', index=False, encoding='utf-8-sig')
    return summary

def run_all():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for experiment in load_experiments():
        score = evaluate(experiment)
        rows.append(score)
        print(f"{score['display_name']} ({score['n_movies']}편, {score['n_features']}변수): "
              f"Accuracy={score['accuracy']:.3f}, F1={score['f1']:.3f}, AUC={score['roc_auc']:.3f}")
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'model_comparison.csv', index=False, encoding='utf-8-sig')
    return result

if __name__ == '__main__':
    run_all()
