import pandas as pd

# 先頭の不要行をスキップ（行番号は0から）
df = pd.read_csv(
    "data2019_2021.csv",
    skiprows=5,       # 0～3行目を飛ばす
    encoding="cp932", # Shift-JIS対応
    header=None        # 列名はあとで設定
)

# 列名を付ける
df.columns = ["date","tavg","tavg_q","tavg_num","tmax","tmax_q","tmax_num","tmin","tmin_q","tmin_num"]

# 必要な列だけ数値化
df["tavg"] = pd.to_numeric(df["tavg"], errors="coerce")
df["tmax"] = pd.to_numeric(df["tmax"], errors="coerce")
df["tmin"] = pd.to_numeric(df["tmin"], errors="coerce")

# GDD計算
T_base = 10
df["gdd_day"] = (df["tavg"] - T_base).clip(lower=0)


# # 累積GDDが200以上なら刈り取り推奨
# threshold = 200
# df['刈り取り推奨'] = df['gdd_cum'] >= threshold

threshold = 200
gdd_cum = 0  # 累積GDDの初期値
df["刈り取り推奨"] = False  # 初期化


for i, row in df.iterrows():
    gdd_cum += row["gdd_day"]  # その日のGDDを累積
    df.at[i, "gdd_cum"] = gdd_cum  # 👈 DataFrameに保存
    if gdd_cum >= threshold:       # 閾値を超えたら
        df.at[i, "刈り取り推奨"] = True
        gdd_cum = 0  # リセット
print(df[df['刈り取り推奨']])

# 出力用に必要な列だけ
df_out = df[["date","tmax","tmin","tavg","gdd_day","gdd_cum","刈り取り推奨"]]
df_out.to_csv("gdd_result_with_cut_v2.csv", index=False)

print(df_out.head())
