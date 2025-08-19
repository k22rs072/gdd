import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

# CSV を読み込み
df = pd.read_csv("gdd_result_with_cut.csv")

# 特徴量とラベルを分ける
X = df[["gdd_cum"]]  # 累積GDDを使う
y = df["刈り取り推奨"].astype(int)  # True/False → 1/0

# モデルを学習
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# 保存
joblib.dump(model, "dt_model.joblib")
print("✅ モデルを保存しました！")
