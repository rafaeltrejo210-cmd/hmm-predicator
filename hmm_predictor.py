import yfinance as yf
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ccxt


class HMMTrendPredictor:
    def __init__(self, symbol, timeframe, n_regimes, data_source='yfinance', exchange='binance'):
        self.symbol = symbol
        self.timeframe = timeframe
        self.n_regimes = n_regimes
        self.data_source = data_source
        self.exchange = exchange
        self.model = None
        self.scaler = StandardScaler()
        self.df = None
        self.regime_config = self._get_regime_config(n_regimes)

    def _get_regime_config(self, n):
        color_map = ['#9b59b6', '#e74c3c', '#e67e22', '#f1c40f', '#1abc9c', '#2ecc71', '#3498db']
        if n == 3:
            return [("Tendencia Bajista", color_map[1]), ("Consolidación", color_map[3]), ("Tendencia Alcista", color_map[5])]
        elif n == 4:
            return [("Tendencia Bajista", color_map[1]), ("Consolidación Bajista", color_map[2]),
                    ("Consolidación Alcista", color_map[3]), ("Tendencia Alcista", color_map[5])]
        elif n == 5:
            return [("Crash Extremo", color_map[0]), ("Tendencia Bajista", color_map[1]), ("Consolidación", color_map[3]),
                    ("Tendencia Alcista", color_map[4]), ("Euforia", color_map[5])]
        elif n == 6:
            return [("Crash Extremo", color_map[0]), ("Tendencia Bajista Fuerte", color_map[1]), ("Tendencia Bajista Débil", color_map[2]),
                    ("Consolidación", color_map[3]), ("Tendencia Alcista", color_map[4]), ("Euforia / Parabólico", color_map[5])]
        else:
            return [("Crash Extremo", color_map[0]), ("Bajista Fuerte", color_map[1]), ("Bajista Débil", color_map[2]),
                    ("Consolidación", color_map[3]), ("Alcista Débil", color_map[4]), ("Alcista Fuerte", color_map[5]), ("Euforia", color_map[6])]

    def fetch_data(self, period="max"):
        tf_map = {'5m': '5m', '15m': '15m', '1h': '1h', '4h': '1h', '1d': '1d', '1wk': '1wk'}
        interval = tf_map.get(self.timeframe, '1d')
        self.symbol = self.symbol.strip().upper()

        if self.data_source == 'ccxt':
            try:
                exchange_class = getattr(ccxt, self.exchange)()
                exchange_class.enableRateLimit = True
                ccxt_tf_map = {'5m': '5m', '15m': '15m', '1h': '1h', '4h': '4h', '1d': '1d', '1wk': '1w'}
                ccxt_tf = ccxt_tf_map.get(self.timeframe, '1d')
                ohlcv = exchange_class.fetch_ohlcv(self.symbol, ccxt_tf, limit=1000)
                if not ohlcv:
                    raise ValueError(f"No se pudieron obtener datos CCXT para '{self.symbol}'.")
                df_ccxt = pd.DataFrame(ohlcv, columns=['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'])
                df_ccxt['timestamp'] = pd.to_datetime(df_ccxt['timestamp'], unit='ms')
                df_ccxt.set_index('timestamp', inplace=True)
                self.df = df_ccxt
            except Exception as e:
                raise ValueError(f"CCXT Error: {e}")
        else:
            if self.symbol.endswith("USDT"):
                self.symbol = self.symbol.replace("USDT", "-USD")
            self.df = yf.download(self.symbol, interval=interval, period=period, progress=False)
            if self.df.empty and period == "60d":
                for fallback in ["45d", "30d", "15d", "7d", "5d"]:
                    self.df = yf.download(self.symbol, interval=interval, period=fallback, progress=False)
                    if not self.df.empty:
                        break
            if self.df.empty and interval == '1d':
                self.df = yf.download(self.symbol, interval='1d', period="5y", progress=False)
            if self.df.empty:
                raise ValueError(f"No se pudieron obtener datos para '{self.symbol}'. Verifica el ticker o el timeframe.")
            if isinstance(self.df.columns, pd.MultiIndex):
                self.df.columns = self.df.columns.get_level_values(0)

        self.df.dropna(inplace=True)
        # Limitar a los últimos 1500 registros para que el entrenamiento sea rápido
        if len(self.df) > 1000:
            self.df = self.df.iloc[-1000:]

    def prepare_features(self):
        self.df['returns'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
        self.df['range'] = (self.df['High'] - self.df['Low']) / self.df['Close']
        self.df['ma_ratio'] = self.df['Close'] / self.df['Close'].rolling(window=20).mean() - 1
        self.df.dropna(inplace=True)
        return self.df[['returns', 'range', 'ma_ratio']].values

    def train(self):
        X = self.prepare_features()
        X_scaled = self.scaler.fit_transform(X)
        self.model = GaussianHMM(n_components=self.n_regimes, covariance_type="full", n_iter=1000, random_state=42)
        self.model.fit(X_scaled)
        mean_returns = np.array([self.model.means_[i][0] for i in range(self.n_regimes)])
        order = np.argsort(mean_returns)
        state_map = {old: new for new, old in enumerate(order)}
        raw_states = self.model.predict(X_scaled)
        self.df['state'] = [state_map[s] for s in raw_states]
        raw_posteriors = self.model.predict_proba(X_scaled)
        for new_idx in range(self.n_regimes):
            old_idx = order[new_idx]
            self.df[f'prob_state_{new_idx}'] = raw_posteriors[:, old_idx]

    def get_current_regime(self):
        if self.df is None or 'state' not in self.df.columns:
            return None, None, {}
        last_state = int(self.df['state'].iloc[-1])
        name, color = self.regime_config[last_state]
        probs = {self.regime_config[i][0]: float(self.df[f'prob_state_{i}'].iloc[-1]) for i in range(self.n_regimes)}
        return name, color, probs

    def plot_results(self):
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            vertical_spacing=0.03, row_heights=[0.75, 0.25],
                            subplot_titles=(None, None))

        fig.add_trace(go.Scatter(x=self.df.index, y=self.df['Close'],
                                 line=dict(color='rgba(255,255,255,0.4)', width=1),
                                 name='Precio'), row=1, col=1)

        for i in range(self.n_regimes):
            name, color = self.regime_config[i]
            mask = self.df['state'] == i
            fig.add_trace(go.Scatter(
                x=self.df.index[mask], y=self.df['Close'][mask],
                mode='markers', name=f'S{i}: {name}',
                marker=dict(color=color, size=6, symbol='diamond')
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=self.df.index, y=self.df[f'prob_state_{i}'],
                name=f'S{i}: {name}', stackgroup='one', line=dict(color=color, width=0),
                fillcolor=color
            ), row=2, col=1)

        df_plot = self.df.copy()
        df_plot['state_change'] = df_plot['state'].diff().ne(0)
        df_plot['group'] = df_plot['state_change'].cumsum()

        for group_id, group_df in df_plot.groupby('group'):
            state = group_df['state'].iloc[0]
            color = self.regime_config[state][1]
            fig.add_vrect(
                x0=group_df.index[0], x1=group_df.index[-1],
                fillcolor=color, opacity=0.15, layer="below", line_width=0,
                row=1, col=1
            )

        fig.update_layout(
            height=650,
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor='rgba(14,14,20,1)',
            paper_bgcolor='rgba(14,14,20,1)',
            font=dict(color='#e0e0e0'),
            showlegend=False,
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False, title='Precio'),
            xaxis2=dict(showgrid=False),
            yaxis2=dict(showgrid=False, title='Probabilidades Posteriores', range=[0, 1], tickformat='.0%')
        )
        return fig
