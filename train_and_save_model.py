# train_and_save_model.py
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

# --- 設定 ---
CSV = "gdd_result_with_cut.csv"   # 前処理済みファイル（date,tmax,tmin,tavg,gdd_day,gdd_cum,刈り取り推奨,target）
MODEL_OUT = "dt_model.joblib"

# --- 1) データ読み込み・準備 ---
df = pd.read_csv(CSV, parse_dates=["date"])
# 特徴量（必要なら追加・変更可）
X = df[['tmax','tmin','tavg','gdd_day','gdd_cum']].fillna(0)
y = df['刈り取り推奨'].astype(int)   # あるいは df['target'] (0/1) を使う

# --- 2) 学習/検証分割 ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- 3) モデル作成・交差検証で目安を見る ---
model = DecisionTreeClassifier(random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")  # F1で確認
print("CV F1 scores:", cv_scores, " mean:", cv_scores.mean())

# --- 4) 最終学習・テスト評価 ---
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall:", recall_score(y_test, y_pred, zero_division=0))
print("F1:", f1_score(y_test, y_pred, zero_division=0))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# --- 5) 重要度（参考） ---
importances = model.feature_importances_
for feat, imp in zip(X.columns, importances):
    print(f"{feat}: {imp:.3f}")

# --- 6) モデルを保存 ---
joblib.dump(model, MODEL_OUT)
print(f"[INFO] Model saved -> {MODEL_OUT}")
