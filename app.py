from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title="시그마 기반 분할매수 계산기", layout="wide")

TRADING_DAYS = 252
CA_BUNDLE_PATH = Path(__file__).parent / "combined_ca.pem"


def _make_session():
    """사내/백신 SSL 인터셉트 환경에서도 동작하도록 Windows Root CA를 포함한
    인증서 묶음을 사용하는 curl_cffi 세션을 생성. 묶음이 없으면 기본 동작."""
    if not CA_BUNDLE_PATH.exists():
        return None
    from curl_cffi import requests as cf_requests

    return cf_requests.Session(impersonate="chrome", verify=str(CA_BUNDLE_PATH))


@st.cache_data(ttl=3600)
def load_data(ticker: str, years: int) -> pd.DataFrame:
    session = _make_session()
    df = yf.download(ticker, period=f"{years}y", auto_adjust=True, progress=False, session=session)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Close"]].dropna()
    return df


def compute_stats(df: pd.DataFrame, ma_window: int, vol_window: int):
    df = df.copy()
    df["LogRet"] = np.log(df["Close"] / df["Close"].shift(1))
    df["MA"] = df["Close"].rolling(ma_window).mean()
    df["RollVol"] = df["LogRet"].rolling(vol_window).std() * np.sqrt(TRADING_DAYS)
    # 가격 대비 이동평균 편차를 연환산 변동성(시그마)로 정규화
    df["LogDevFromMA"] = np.log(df["Close"] / df["MA"])
    df["Sigma"] = df["LogDevFromMA"] / (df["RollVol"] / np.sqrt(TRADING_DAYS) * np.sqrt(ma_window))
    df["AllTimeHigh"] = df["Close"].cummax()
    df["DDFromATH"] = df["Close"] / df["AllTimeHigh"] - 1
    df["High52w"] = df["Close"].rolling(252, min_periods=20).max()
    df["DDFrom52w"] = df["Close"] / df["High52w"] - 1
    return df.dropna(subset=["MA", "RollVol"])


def classify_regime(sigma: float, dd_ath: float) -> tuple[str, str]:
    score = 0
    if sigma <= -1.0 or dd_ath <= -0.10:
        score = 1
    if sigma <= -1.5 or dd_ath <= -0.20:
        score = 2
    if sigma <= -2.5 or dd_ath <= -0.30:
        score = 3
    if sigma <= -3.5 or dd_ath <= -0.40:
        score = 4
    labels = {
        0: ("정상", "🟢"),
        1: ("관심 구간", "🟡"),
        2: ("하락장 진입", "🟠"),
        3: ("심각한 하락장", "🔴"),
        4: ("패닉/극단적 하락", "🟣"),
    }
    name, icon = labels[score]
    return name, icon


def generate_stages(df: pd.DataFrame, num_stages: int, ma_window: int, dd_min: float = -0.08):
    """분할 매수 횟수만큼 전고점 대비 하락률 트리거 구간을 해당 종목의 실제
    역사적 최대 낙폭(dd_max)까지 균등 보간하고, 각 구간의 시그마는 해당 종목의
    실제 변동성으로부터 환산해 표시. 하락이 깊을수록 비중을 늘리는(역피라미드)
    가중치를 부여."""
    annual_vol = float(df["RollVol"].iloc[-1])
    dd_max = float(df["DDFromATH"].min())
    # 역사적 최대 낙폭이 dd_min보다 얕으면(드물게 변동성이 매우 작은 종목) 최소 폭 보장
    dd_max = min(dd_max, dd_min * 3)

    if num_stages == 1:
        dd_points = [dd_min]
    else:
        dd_points = list(np.linspace(dd_min, dd_max, num_stages))

    # 전고점 대비 낙폭(dd)을 해당 종목의 실제 연환산 변동성 기준 시그마로 환산
    # (이동평균 기간(ma_window)에 해당하는 변동성 스케일로 정규화)
    vol_scale = annual_vol * np.sqrt(ma_window / TRADING_DAYS)
    sigma_points = [float(np.log(1 + dd) / vol_scale) for dd in dd_points]

    raw_weights = np.arange(1, num_stages + 1)  # 뒤로 갈수록(더 깊은 하락) 비중 증가
    weights = raw_weights / raw_weights.sum()
    return [
        {"dd": dd_points[i], "sigma": sigma_points[i], "weight": float(weights[i])}
        for i in range(num_stages)
    ]


def historical_forward_stats(df: pd.DataFrame, dd_threshold: float, horizon_years: float):
    """과거 해당 하락률 구간에 처음 진입한 시점들 기준, horizon_years 보유 시 수익률 분포(평균/표준편차)."""
    horizon_days = int(horizon_years * TRADING_DAYS)
    is_below = df["DDFromATH"] <= dd_threshold
    crossings = is_below & ~is_below.shift(1, fill_value=False)
    entry_idx = np.where(crossings.values)[0]

    returns = []
    for idx in entry_idx:
        target_idx = idx + horizon_days
        if target_idx < len(df):
            entry_price = df["Close"].iloc[idx]
            exit_price = df["Close"].iloc[target_idx]
            returns.append(exit_price / entry_price - 1)

    if not returns:
        return None, None, 0
    returns = np.array(returns)
    return float(returns.mean()), float(returns.std()), len(returns)


def build_buy_plan(df: pd.DataFrame, current_price: float, ath: float, total_amount: float, num_stages: int, horizon_years: float, ma_window: int):
    stages = generate_stages(df, num_stages, ma_window)
    rows = []
    for s in stages:
        trigger_price = ath * (1 + s["dd"])
        amount = total_amount * s["weight"]
        mean_ret, std_ret, n = historical_forward_stats(df, s["dd"], horizon_years)
        rows.append(
            {
                "전고점 대비": f"{s['dd']*100:.0f}%",
                "근사 시그마": f"{s['sigma']:.1f}σ",
                "추천 매수가": round(trigger_price, 2),
                "배분 비중": f"{s['weight']*100:.1f}%",
                "매수 금액": round(amount, 0),
                "이미 도달?": "✅" if current_price <= trigger_price else "—",
                f"{horizon_years:.0f}년 후 기대수익률": f"{mean_ret*100:.1f}%" if mean_ret is not None else "데이터 부족",
                "리스크(표준편차)": f"{std_ret*100:.1f}%" if std_ret is not None else "—",
                "과거 사례 수": n,
            }
        )
    plan_df = pd.DataFrame(rows)
    used = plan_df.loc[plan_df["이미 도달?"] == "✅", "매수 금액"].sum()
    remaining = total_amount - used
    return plan_df, used, remaining


def compute_bollinger(df: pd.DataFrame, window: int = 20):
    """제도권주식분석 채널 스타일 볼린저밴드 시그마 매매법에 필요한 지표.
    20일 이동평균선과 표준편차 기반 ±2σ/±3σ 밴드."""
    df = df.copy()
    df["BB_MA"] = df["Close"].rolling(window).mean()
    df["BB_STD"] = df["Close"].rolling(window).std()
    df["BB_Sigma"] = (df["Close"] - df["BB_MA"]) / df["BB_STD"]
    df["BB_Upper2"] = df["BB_MA"] + 2 * df["BB_STD"]
    df["BB_Lower2"] = df["BB_MA"] - 2 * df["BB_STD"]
    df["BB_Lower3"] = df["BB_MA"] - 3 * df["BB_STD"]
    return df


def compute_rsi(df: pd.DataFrame, window: int = 14):
    df = df.copy()
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    return df


def bollinger_stage_status(df: pd.DataFrame, lookback: int = 10):
    """현재 위치가 4단계(정상/1차 진입/2차 진입/반등 확인) 중 어디인지 판정."""
    sigma_now = float(df["BB_Sigma"].iloc[-1])
    recent_min_sigma = float(df["BB_Sigma"].iloc[-lookback:].min())

    if sigma_now <= -3:
        return "2차 매수권 (-3σ 이하)", "🔴", 2
    if sigma_now <= -2:
        return "1차 매수권 (-2σ ~ -3σ)", "🟠", 1
    if recent_min_sigma <= -2 and sigma_now > -2:
        return "반등 확인 구간 (밴드 내부 복귀)", "🟢", 3
    return "평상시 (대기)", "⚪", 0


def build_bollinger_plan(df: pd.DataFrame, total_amount: float, w1: float, w2: float):
    """블로그 기준 3단계 비중(1차 10~20%, 2차 30~40%, 3차 잔여)으로 매수 추천가 산출."""
    last = df.iloc[-1]
    ma = float(last["BB_MA"])
    std = float(last["BB_STD"])
    w3 = max(0.0, 1.0 - w1 - w2)

    rows = [
        {
            "단계": "1차 (-2σ 이탈)",
            "추천 매수가": round(ma - 2 * std, 2),
            "배분 비중": f"{w1*100:.0f}%",
            "매수 금액": round(total_amount * w1, 0),
        },
        {
            "단계": "2차 (-3σ 터치)",
            "추천 매수가": round(ma - 3 * std, 2),
            "배분 비중": f"{w2*100:.0f}%",
            "매수 금액": round(total_amount * w2, 0),
        },
        {
            "단계": "3차 (밴드 내부 복귀 확인 후 잔여)",
            "추천 매수가": "밴드(−2σ) 위 회복 + 양봉 확인 시",
            "배분 비중": f"{w3*100:.0f}%",
            "매수 금액": round(total_amount * w3, 0),
        },
    ]
    sell_rows = [
        {"목표": "1차 목표가 (20일선 복귀)", "가격": round(ma, 2)},
        {"목표": "2차 목표가 (+2σ 상한)", "가격": round(ma + 2 * std, 2)},
    ]
    return pd.DataFrame(rows), pd.DataFrame(sell_rows)


def overall_expected_return_risk(df: pd.DataFrame, horizon_years: float):
    """현재 시점에 일시 매수했다고 가정할 때, 과거 전체 구간 기준 horizon 보유 수익률 분포."""
    horizon_days = int(horizon_years * TRADING_DAYS)
    closes = df["Close"].values
    if len(closes) <= horizon_days:
        return None, None
    rets = closes[horizon_days:] / closes[:-horizon_days] - 1
    return float(np.mean(rets)), float(np.std(rets))


st.title("📉 시그마 기반 분할매수 계산기")
st.caption("20년 역사적 통계(표준편차·시그마)를 기반으로 하락장 여부를 판정하고, 단계별 분할매수 금액을 계산합니다.")

with st.sidebar:
    st.header("입력")
    ticker = st.text_input("티커 (예: SPY, QQQ, AAPL, 005930.KS)", value="SPY").strip().upper()
    years = st.slider("분석 기간(년)", min_value=5, max_value=25, value=20)
    ma_window = st.number_input("이동평균 기간(거래일)", value=200, step=10)
    vol_window = st.number_input("변동성 산출 기간(거래일)", value=252, step=10)
    invest_amount = st.number_input("총 투자(매수) 금액", min_value=0.0, value=10_000_000.0, step=100000.0, format="%.0f")
    num_stages = st.number_input("분할 매수 횟수", min_value=1, max_value=15, value=5, step=1)
    horizon_years = st.slider("기대수익률 산출 보유기간(년)", min_value=1, max_value=20, value=10)

    st.divider()
    st.caption("볼린저밴드 시그마 매매법 (단기 평균회귀)")
    bb_window = st.number_input("볼린저밴드 이동평균 기간(일)", value=20, step=1, min_value=5)
    bb_w1 = st.slider("1차 매수 비중 (-2σ 이탈)", min_value=0.10, max_value=0.20, value=0.15, step=0.01)
    bb_w2 = st.slider("2차 매수 비중 (-3σ 터치)", min_value=0.30, max_value=0.40, value=0.35, step=0.01)

    run = st.button("분석 실행", type="primary")

if run or ticker:
    if not ticker:
        st.warning("티커를 입력하세요.")
        st.stop()

    raw = load_data(ticker, years)
    if raw.empty:
        st.error("데이터를 불러오지 못했습니다. 티커를 확인하세요.")
        st.stop()

    df = compute_stats(raw, ma_window, vol_window)
    if df.empty:
        st.error("통계 계산에 필요한 데이터가 부족합니다. 기간을 늘려보세요.")
        st.stop()

    last = df.iloc[-1]
    current_price = float(last["Close"])
    sigma_now = float(last["Sigma"])
    dd_ath_now = float(last["DDFromATH"])
    dd_52w_now = float(last["DDFrom52w"])
    ath = float(df["AllTimeHigh"].iloc[-1])

    regime, icon = classify_regime(sigma_now, dd_ath_now)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("현재가", f"{current_price:,.2f}")
    c2.metric("현재 시그마(σ)", f"{sigma_now:.2f}")
    c3.metric("전고점 대비", f"{dd_ath_now*100:.1f}%")
    c4.metric("52주 최고 대비", f"{dd_52w_now*100:.1f}%")

    st.subheader(f"{icon} 현재 시장 상태: **{regime}**")

    st.divider()
    st.subheader(f"💰 분할매수 플랜 ({num_stages}회 분할)")
    plan_df, used, remaining = build_buy_plan(df, current_price, ath, invest_amount, int(num_stages), float(horizon_years), int(ma_window))
    st.dataframe(plan_df, use_container_width=True, hide_index=True)
    cc1, cc2 = st.columns(2)
    cc1.metric("현재까지 집행되었어야 할 금액", f"{used:,.0f}")
    cc2.metric("남은 대기 금액", f"{remaining:,.0f}")
    st.caption(
        f"※ 기대수익률·리스크는 과거 {years}년 중 각 하락 구간에 처음 진입했던 시점부터 "
        f"{horizon_years:.0f}년 보유했을 때 실제 수익률의 평균/표준편차입니다. 사례 수가 적으면 신뢰도가 낮습니다."
    )

    st.divider()
    st.subheader("📐 볼린저밴드 시그마 매매법 (단기 평균회귀, 제도권주식분석 채널 스타일)")
    st.caption(
        f"{bb_window}일 이동평균 ± 표준편차 기준. 지수형 ETF·우량 대형주에만 적용 권장 — "
        "개별 잡주는 정규분포를 벗어나 회귀하지 않을 수 있습니다."
    )

    bb_df = compute_bollinger(df, int(bb_window))
    bb_df = compute_rsi(bb_df)
    bb_last = bb_df.iloc[-1]
    bb_sigma_now = float(bb_last["BB_Sigma"])
    rsi_now = float(bb_last["RSI"]) if not pd.isna(bb_last["RSI"]) else None

    stage_label, stage_icon, stage_score = bollinger_stage_status(bb_df)

    bc1, bc2, bc3 = st.columns(3)
    bc1.metric(f"현재 {bb_window}일 시그마", f"{bb_sigma_now:.2f}σ")
    bc2.metric("RSI(14)", f"{rsi_now:.1f}" if rsi_now is not None else "—", "과매도" if rsi_now is not None and rsi_now < 30 else None)
    bc3.metric("현재 단계", f"{stage_icon} {stage_label}")

    bb_plan_df, bb_sell_df = build_bollinger_plan(bb_df, invest_amount, bb_w1, bb_w2)
    st.dataframe(bb_plan_df, use_container_width=True, hide_index=True)
    st.write("**매도 목표가**")
    st.dataframe(bb_sell_df, use_container_width=True, hide_index=True)

    # 밴드워크(하락 고착화) 경고: 최근 N일간 -3σ 이탈 후에도 복귀하지 못한 경우
    recent_band = bb_df["BB_Sigma"].iloc[-10:]
    if (recent_band <= -3).sum() >= 5:
        st.warning("⚠️ 최근 10거래일 중 절반 이상 -3σ 밖에 머물렀습니다 (밴드워크 가능성). 추세 고착화 시 손절/비중 축소를 검토하세요.")

    fig_bb = go.Figure()
    fig_bb.add_trace(go.Scatter(x=bb_df.index[-252:], y=bb_df["Close"].iloc[-252:], name="종가", line=dict(color="#1f77b4")))
    fig_bb.add_trace(go.Scatter(x=bb_df.index[-252:], y=bb_df["BB_MA"].iloc[-252:], name=f"{bb_window}일선", line=dict(color="orange", dash="dash")))
    fig_bb.add_trace(go.Scatter(x=bb_df.index[-252:], y=bb_df["BB_Upper2"].iloc[-252:], name="+2σ", line=dict(color="gray", dash="dot")))
    fig_bb.add_trace(go.Scatter(x=bb_df.index[-252:], y=bb_df["BB_Lower2"].iloc[-252:], name="-2σ", line=dict(color="gray", dash="dot")))
    fig_bb.add_trace(go.Scatter(x=bb_df.index[-252:], y=bb_df["BB_Lower3"].iloc[-252:], name="-3σ", line=dict(color="red", dash="dot")))
    fig_bb.update_layout(height=400, margin=dict(t=20, b=20), title="최근 1년 볼린저밴드")
    st.plotly_chart(fig_bb, use_container_width=True)

    st.divider()
    st.subheader("🎯 현재가 일시매수 vs 분할매수 비교")
    lump_mean, lump_std = overall_expected_return_risk(df, float(horizon_years))
    lc1, lc2 = st.columns(2)
    if lump_mean is not None:
        lc1.metric(f"현재가 일시매수 시 {horizon_years:.0f}년 기대수익률 (과거 전체 평균)", f"{lump_mean*100:.1f}%")
        lc2.metric("리스크(표준편차)", f"{lump_std*100:.1f}%")
    else:
        st.info("보유기간이 분석 기간보다 길어 일시매수 비교 통계를 산출할 수 없습니다. 보유기간을 줄이거나 분석 기간을 늘려보세요.")

    st.divider()
    st.subheader("📊 과거 20년 가격 및 시그마 추이")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="종가", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=df.index, y=df["MA"], name=f"{ma_window}일 이동평균", line=dict(color="orange", dash="dash")))
    fig.update_layout(height=400, margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df.index, y=df["Sigma"], name="시그마", line=dict(color="#d62728")))
    for level in [-1, -1.5, -2.5, -3, -3.5]:
        fig2.add_hline(y=level, line=dict(color="gray", dash="dot"), annotation_text=f"{level}σ")
    fig2.update_layout(height=300, margin=dict(t=20, b=20))
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("📈 과거 하락장 통계 (참고용)"):
        past_min_sigma = df["Sigma"].min()
        past_max_dd = df["DDFromATH"].min()
        st.write(f"- 분석 기간 내 최저 시그마: **{past_min_sigma:.2f}σ**")
        st.write(f"- 분석 기간 내 최대 전고점 대비 하락: **{past_max_dd*100:.1f}%**")
        st.write("- 위 분할매수 플랜의 트리거 구간은 이 통계를 참고해 설정되었습니다. 필요 시 코드 내 `stages` 값을 조정하세요.")
