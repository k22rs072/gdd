import pandas as pd
import matplotlib.pyplot as plt

# # 基準温度（℃）
# Tb = 8

# # CSVファイル読み込み
# df = pd.read_csv("weather.csv", parse_dates=["date"])

# # 日平均気温
# df["tavg"] = (df["tmax"] + df["tmin"]) / 2

# # その日のGDD（0未満は0に）
# df["gdd_day"] = (df["tavg"] - Tb).clip(lower=0)

# # 累積GDD
# df["gdd_cum"] = df["gdd_day"].cumsum()

# # 結果を画面に表示
# print(df)

# 結果をファイルにも保存
# df.to_csv("gdd_result.csv", index=False)
# print("\n[INFO] 計算完了: gdd_result.csv を出力しました。")


Tb = 8
GDD_target = 153  # セイタカアワダチソウの刈り取り目標（例）

# データ読み込み
df = pd.read_csv("weather.csv", parse_dates=["date"])
df["tavg"] = (df["tmax"] + df["tmin"]) / 2
df["gdd_day"] = (df["tavg"] - Tb).clip(lower=0)
df["gdd_cum"] = df["gdd_day"].cumsum()
df["刈り取り推奨"] = df["gdd_cum"] >= GDD_target

plt.rcParams["font.family"] = "Hiragino Maru Gothic Pro" # 文字化け防止
# グラフ描画
plt.figure(figsize=(10,5))
plt.plot(df["date"], df["gdd_cum"], label="累積GDD", marker="o")
plt.axhline(y=GDD_target, color="red", linestyle="--", label="刈り取り目標GDD")

# 刈り取り推奨日を赤い点で強調
cut_dates = df[df["刈り取り推奨"]]["date"]
cut_gdd = df[df["刈り取り推奨"]]["gdd_cum"]
plt.scatter(cut_dates, cut_gdd, color="red", s=100, zorder=5)

plt.xlabel("日付")
plt.ylabel("累積GDD")
plt.title("セイタカアワダチソウの刈り取り予測")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()