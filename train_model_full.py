import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
import joblib

# CSV読み込み
df = pd.read_csv("gdd_result_with_cut.csv")

# 特徴量（複数列）と目的変数
features = ['tmax', 'tmin', 'tavg', 'gdd_day', 'gdd_cum']
X = df[features].fillna(0)
y = df['刈り取り推奨'].astype(int)

# 前処理: 数値列を標準化
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), features)
])

# パイプラインに前処理 + モデルをセット
pipeline = Pipeline([
    ('pre', preprocessor),
    ('clf', DecisionTreeClassifier(random_state=42))
])

# 学習
pipeline.fit(X, y)

# 保存（Pipeline込みで保存すると学習時の特徴列も保持される）
joblib.dump(pipeline, "dt_model_full.joblib")
print("✅ 複数特徴モデルを保存しました: dt_model_full.joblib")
