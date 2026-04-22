import streamlit as st
from hmm_predictor import HMMTrendPredictor

st.set_page_config(page_title="HMM Trend Predictor", layout="wide", page_icon="📈")

# ── Estilos ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    body, .stApp { background-color: #0e0e14; color: #e0e0e0; }
    .block-container { padding-top: 1.5rem; }
    .regime-badge {
        display: inline-block;
        padding: 10px 22px;
        border-radius: 8px;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
    }
    .prob-bar-label { font-size: 0.82rem; color: #aaa; margin-bottom: 2px; }
    [data-testid="stSidebar"] { background-color: #11111a; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuración")

    data_source = st.radio("Fuente de datos", ["yfinance", "ccxt"], horizontal=True)

    if data_source == "ccxt":
        exchange = st.selectbox("Exchange", ["binance", "bybit", "okx", "kraken", "coinbase"])
        symbol   = st.text_input("Par (ej: BTC/USDT)", value="BTC/USDT")
    else:
        exchange = "binance"
        symbol   = st.text_input("Ticker (ej: BTC-USD, AAPL, SPY)", value="BTC-USD")

    timeframe = st.selectbox("Timeframe", ["5m", "15m", "1h", "4h", "1d", "1wk"], index=4)
    n_regimes = st.slider("Número de regímenes", min_value=3, max_value=7, value=5)

    period_options = {
        "5 días": "5d", "15 días": "15d", "1 mes": "1mo", "3 meses": "3mo",
        "6 meses": "6mo", "1 año": "1y", "2 años": "2y", "5 años": "5y", "Máximo": "max"
    }
    period_label = st.selectbox("Período histórico", list(period_options.keys()), index=8)
    period = period_options[period_label]

    run_btn = st.button("▶ Analizar", use_container_width=True, type="primary")

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("## 📈 HMM Trend Predictor")
st.caption("Identificación de regímenes de mercado mediante Hidden Markov Models")

if run_btn:
    with st.spinner("Descargando datos y entrenando modelo..."):
        try:
            predictor = HMMTrendPredictor(
                symbol=symbol,
                timeframe=timeframe,
                n_regimes=n_regimes,
                data_source=data_source,
                exchange=exchange
            )
            predictor.fetch_data(period=period)
            predictor.train()

            # ── Régimen actual ────────────────────────────────────────────────
            regime_name, regime_color, probs = predictor.get_current_regime()

            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("**Régimen actual**")
                st.markdown(
                    f'<div class="regime-badge" style="background:{regime_color}22;'
                    f'border:2px solid {regime_color};color:{regime_color}">'
                    f'{regime_name}</div>',
                    unsafe_allow_html=True
                )
                last_price = predictor.df['Close'].iloc[-1]
                last_return = predictor.df['returns'].iloc[-1] * 100
                ret_color = "#2ecc71" if last_return >= 0 else "#e74c3c"
                st.metric("Último precio", f"{last_price:,.4f}",
                          delta=f"{last_return:+.2f}%")

            with col2:
                st.markdown("**Probabilidades posteriores**")
                for name, prob in sorted(probs.items(), key=lambda x: -x[1]):
                    color = next(c for (n, c) in predictor.regime_config if n == name)
                    st.markdown(f'<div class="prob-bar-label">{name}</div>', unsafe_allow_html=True)
                    st.progress(prob, text=f"{prob:.1%}")

            st.divider()

            # ── Gráfico principal ─────────────────────────────────────────────
            fig = predictor.plot_results()
            st.plotly_chart(fig, use_container_width=True)

            # ── Leyenda de colores ────────────────────────────────────────────
            st.markdown("**Leyenda de regímenes**")
            cols = st.columns(n_regimes)
            for i, (name, color) in enumerate(predictor.regime_config):
                with cols[i]:
                    st.markdown(
                        f'<div style="background:{color}22;border:1.5px solid {color};'
                        f'border-radius:6px;padding:6px 10px;font-size:0.78rem;color:{color};'
                        f'text-align:center"><b>S{i}</b><br>{name}</div>',
                        unsafe_allow_html=True
                    )

        except ValueError as e:
            st.error(f"Error: {e}")
        except Exception as e:
            st.error(f"Error inesperado: {e}")
            st.exception(e)
else:
    st.info("Configura los parámetros en el panel izquierdo y presiona **▶ Analizar**.")
