# gdd_app_predict.py (改良版)
import matplotlib
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import plotly.graph_objects as go

matplotlib.rcParams['font.family'] = 'AppleGothic'  # MacならAppleGothic
matplotlib.rcParams['axes.unicode_minus'] = False   # 負の値のマイナスも正しく表示

st.set_page_config(layout="wide")
st.title("雑草刈り予測アプリ（モデル読み込み版）")

# --- モデルロード（Pipelineで学習・保存したファイル名に合わせる） ---
MODEL = "dt_model_full_v2.joblib"  # ← train_model_full.py で作ったファイル名に合わせること
try:
    pipeline = joblib.load(MODEL)
except FileNotFoundError:
    st.error(f"モデルファイルが見つかりません: {MODEL}\nまず train_model_full.py を実行してモデルを作成してください。")
    st.stop()

st.caption(f"読み込んだモデル: {MODEL}")

# 学習時に使った列（train_model_full.py と同じ順序にすること）
features = ['tmax', 'tmin', 'tavg', 'gdd_day', 'gdd_cum']

uploaded = st.file_uploader("前処理済CSVをアップロードしてください（UTF-8）", type="csv")
if uploaded:
    # CSV読み込み
    try:
        df = pd.read_csv(uploaded, parse_dates=["date"], encoding="utf-8")
    except Exception as e:
        st.error(f"CSV読み込みでエラー: {e}")
        st.stop()

    st.subheader("データプレビュー")
    st.dataframe(df.head(30))

    # 必要列チェック
    missing = [c for c in features if c not in df.columns]
    if missing:
        st.error(f"CSVに不足している列があります: {missing}\nCSVを前処理（列名の確認）して再アップロードしてください。")
        st.stop()

    # 特徴量抽出（学習時と同じ列順）
    X = df[features].fillna(0)

    # 予測（Pipelineなら前処理も含まれるのでそのまま渡せる）
    try:
        preds = pipeline.predict(X)
    except Exception as e:
        st.error(f"モデル予測でエラーが起きました: {e}")
        st.stop()

    df['pred_cut'] = preds.astype(int)  # 0/1に統一

    st.markdown("### 刈り取り予測（0=不要, 1=推奨）")
    st.dataframe(df[['date','gdd_cum','pred_cut']].head(30))

    # 最初に1になった日を表示
    first_idx = df.index[df['pred_cut'] == 1].tolist()
    if first_idx:
        i = first_idx[0]
        st.success(f"🔔 初回のモデル予測 刈り取り推奨日: {pd.to_datetime(df.loc[i,'date']).date()} (累積GDD={df.loc[i,'gdd_cum']})")
    else:
        st.info("現データではモデルは「刈り取り不要」と予測しています。")

    # グラフ表示（figを渡す）
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(df['date'], df['gdd_cum'], marker='o', label='累積GDD')
    cut_idx = df[df['pred_cut'] == 1]
    if not cut_idx.empty:
        ax.scatter(cut_idx['date'], cut_idx['gdd_cum'], color='red', s=80, label='モデル予測: 刈り取り')
    ax.axhline(y=df['gdd_cum'].max()*0.8, color='gray', linestyle='--', alpha=0.3)
    ax.set_xlabel("日付")
    ax.set_ylabel("累積GDD")
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig)
    fig = go.Figure()



    # 累積GDDの折れ線
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["gdd_cum"],
        mode="lines+markers",
        name="累積GDD",
        line=dict(color="blue")
    ))

    # 刈り取り推奨の点
    cut_idx = df[df["pred_cut"] == 1]
    if not cut_idx.empty:
        fig.add_trace(go.Scatter(
            x=cut_idx["date"], y=cut_idx["gdd_cum"],
            mode="markers",
            name="モデル予測: 刈り取り",
            marker=dict(color="red", size=10, symbol="circle")
        ))

    # 水平線（最大値の80%）
    fig.add_hline(
        y=df["gdd_cum"].max()*0.8,
        line_dash="dash", line_color="gray", opacity=0.5
    )

    # レイアウト調整
    fig.update_layout(
        title="累積GDDと刈り取り予測",
        xaxis_title="日付",
        yaxis_title="累積GDD",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)