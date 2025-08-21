# train_model_full_v2.py
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import numpy as np

# --- 設定 ---
CSV = "gdd_result_with_cut.csv"
features = ['tmax', 'tmin', 'tavg', 'gdd_day', 'gdd_cum']
MODEL_OUT = "dt_model_full_v2.joblib"
FEATURES_OUT = "dt_model_full_features.npy"  # 列名を別ファイルで保存（安全策）

# --- データ読み込み ---
df = pd.read_csv(CSV)
X = df[features].fillna(0)
y = df['刈り取り推奨'].astype(int)

# --- 分割（時系列でないならランダム分割）---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- SMOTE 適用（学習データのみ） ---
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_train, y_train)
print("Before SMOTE:", y_train.value_counts())
print("After SMOTE:", pd.Series(y_res).value_counts())

# --- 前処理とパイプライン（必要なら StandardScaler を外してもOK）---
preprocessor = ColumnTransformer([('num', StandardScaler(), features)])
pipeline = Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(random_state=42, class_weight='balanced'))])

# --- 交差検証（学習安定度の目安）---
cv_scores = cross_val_score(pipeline, X_res, y_res, cv=5, scoring='f1')
print("CV F1:", cv_scores, " mean:", cv_scores.mean())

# --- 学習 ---
pipeline.fit(X_res, y_res)

# --- テスト評価 ---
y_pred = pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1:", f1_score(y_test, y_pred, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# --- 重要度（決定木の中身にアクセス）---
clf = pipeline.named_steps['clf']
importances = clf.feature_importances_
for feat, imp in zip(features, importances):
    print(f"{feat}: {imp:.3f}")

# --- 保存 ---
joblib.dump(pipeline, MODEL_OUT)
np.save(FEATURES_OUT, np.array(features))
print(f"Saved model -> {MODEL_OUT}")
print(f"Saved features -> {FEATURES_OUT}")
