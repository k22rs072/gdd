# gdd_app_rule.py

import matplotlib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

matplotlib.rcParams['font.family'] = 'AppleGothic'  # MacならAppleGothic
matplotlib.rcParams['axes.unicode_minus'] = False   # 負の値のマイナスも正しく表示

st.set_page_config(layout="wide")
st.title("雑草刈り予測アプリ（ルールベース版）")

uploaded = st.file_uploader("前処理済CSVをアップロードしてください（UTF-8）", type="csv")
if uploaded:
    df = pd.read_csv(uploaded, parse_dates=["date"], encoding="utf-8")

    st.subheader("データプレビュー")
    st.dataframe(df.head(30))

    # 閾値判定（ここは学習用データ作成時と同じロジック）
    threshold = 200
    gdd_cum = 0
    df["刈り取り推奨"] = False
    for i, row in df.iterrows():
        gdd_cum += row["gdd_day"]
        df.at[i, "gdd_cum"] = gdd_cum
        if gdd_cum >= threshold:
            df.at[i, "刈り取り推奨"] = True
            gdd_cum = 0

    st.markdown("### 刈り取り判定結果（ルールベース）")
    st.dataframe(df[['date','gdd_cum','刈り取り推奨']].head(30))

    # グラフ表示
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(df['date'], df['gdd_cum'], marker='o', label='累積GDD')
    cut_idx = df[df['刈り取り推奨']]
    if not cut_idx.empty:
        ax.scatter(cut_idx['date'], cut_idx['gdd_cum'], color='red', s=80, label='刈り取り推奨')
    ax.set_xlabel("日付")
    ax.set_ylabel("累積GDD")
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig)

    # plotly
    fig = go.Figure()
    # 累積GDDの折れ線
    fig.add_trace(go.Scatter(
        x=df['date'],
        y=df['gdd_cum'],
        mode='lines+markers',
        name='累積GDD'
    ))

    # 刈り取り推奨の赤い点
    cut_idx = df[df['刈り取り推奨']]
    if not cut_idx.empty:
        fig.add_trace(go.Scatter(
            x=cut_idx['date'],
            y=cut_idx['gdd_cum'],
            mode='markers',
            marker=dict(color='red', size=10),
            name='ルールベース: 刈り取り'
        ))

    # 補助線（最大値の80%）
    fig.add_hline(
        y=df['gdd_cum'].max()*0.8,
        line_dash="dash",
        line_color="gray",
        opacity=0.3
    )

    fig.update_layout(
        title="累積GDDと刈り取り推奨（ルールベース）",
        xaxis_title="日付",
        yaxis_title="累積GDD",
        legend_title="凡例",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)