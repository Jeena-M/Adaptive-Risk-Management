# combined_strategy.py
# Import individual models (assuming they are in the same directory)
from lstm import get_lstm_signal
from hmm import get_hmm_signal
from sma import get_sma_signal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

class CombinedTradingStrategy:
    def __init__(self, 
                 symbol: str = '^GSPC',
                 start_date: str = '2000-01-01',
                 end_date: str = '2023-12-31',
                 weights: Dict[str, float] = {'lstm': 0.4, 'hmm': 0.3, 'sma': 0.3},
                 window_size: int = 252,  # Size of the sliding window (e.g., 252 trading days = 1 year)
                 step_size: int = 1):  # Step size (e.g., 1 day)
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.weights = weights
        self.window_size = window_size
        self.step_size = step_size
        self.data = None
        self.signals = None
        
    def get_market_data(self) -> pd.DataFrame:
        """Fetch and prepare market data."""
        data = yf.download(self.symbol, start=self.start_date, end=self.end_date)
        self.data = data[['Close']].copy()
        self.data['Returns'] = self.data['Close'].pct_change()
        self.data.dropna(inplace=True)
        return self.data

    def align_signals(self, signals_dict: Dict[str, pd.Series]) -> pd.DataFrame:
        """Align signals from different models to the same timeframe."""
        signals_df = pd.DataFrame(index=self.data.index)
        
        # Add signals from each model
        for name, signal in signals_dict.items():
            if isinstance(signal, pd.Series):
                signals_df[f'{name}_Signal'] = signal
            else:
                signals_df[f'{name}_Signal'] = pd.Series(signal, index=self.data.index)
        
        signals_df = signals_df.fillna(method='ffill').fillna(0)
        return signals_df

    def normalize_signals(self, signals_df: pd.DataFrame) -> pd.DataFrame:
        """Normalize all signals to [-1, 1] range."""
        for col in signals_df.columns:
            max_abs = max(abs(signals_df[col].min()), abs(signals_df[col].max()))
            if max_abs > 0:
                signals_df[col] = signals_df[col] / max_abs
        return signals_df

    def generate_combined_signal(self, start_idx: int, end_idx: int) -> pd.DataFrame:
        """Generate and combine trading signals from all models within the sliding window."""
        print(f"Generating signals from individual models for window {start_idx} to {end_idx}...")
        
        try:
            lstm_signals, lstm_predictions, _ = get_lstm_signal()
        except Exception as e:
            print(f"Error generating LSTM signals: {e}")
            lstm_signals = pd.Series(0, index=self.data.index)
        
        try:
            hmm_data, hidden_states, bull_state, _ = get_hmm_signal()
            hmm_signals = pd.Series(
                np.where(hidden_states == bull_state, 1, -1),
                index=hmm_data.index
            )
        except Exception as e:
            print(f"Error generating HMM signals: {e}")
            hmm_signals = pd.Series(0, index=self.data.index)
        
        try:
            sma_signals = get_sma_signal()
        except Exception as e:
            print(f"Error generating SMA signals: {e}")
            sma_signals = pd.Series(0, index=self.data.index)
        
        # Align and normalize signals
        signals_dict = {
            'LSTM': lstm_signals[start_idx:end_idx],
            'HMM': hmm_signals[start_idx:end_idx],
            'SMA': sma_signals[start_idx:end_idx]
        }
        
        signals_df = self.align_signals(signals_dict)
        signals_df = self.normalize_signals(signals_df)
        
        # Calculate weighted combined signal
        signals_df['Combined_Signal'] = (
            self.weights['lstm'] * signals_df['LSTM_Signal'] +
            self.weights['hmm'] * signals_df['HMM_Signal'] +
            self.weights['sma'] * signals_df['SMA_Signal']
        )
        
        # Generate trading decisions
        signals_df['Trading_Decision'] = pd.cut(
            signals_df['Combined_Signal'],
            bins=[-np.inf, -0.5, -0.1, 0.1, 0.5, np.inf],
            labels=['Strong Sell', 'Sell', 'Hold', 'Buy', 'Strong Buy']
        )
        
        # Calculate strategy returns
        signals_df['Strategy_Returns'] = self.data['Returns'][start_idx:end_idx] * signals_df['Combined_Signal'].shift(1)
        
        return signals_df

    def calculate_metrics(self, signals_df: pd.DataFrame) -> Dict[str, float]:
        """Calculate strategy performance metrics."""
        strategy_returns = signals_df['Strategy_Returns'].dropna()
        
        # Calculate annualized metrics
        annual_return = strategy_returns.mean() * 252 * 100  # Convert to percentage
        annual_vol = strategy_returns.std() * np.sqrt(252) * 100  # Convert to percentage
        sharpe_ratio = (strategy_returns.mean() * 252) / (strategy_returns.std() * np.sqrt(252))
        
        # Calculate drawdown
        cum_returns = (1 + strategy_returns).cumprod()
        rolling_max = cum_returns.expanding().max()
        drawdowns = (cum_returns - rolling_max) / rolling_max
        max_drawdown = drawdowns.min() * 100  # Convert to percentage
        
        # Calculate hit ratio
        hits = np.sum(np.sign(strategy_returns) == np.sign(signals_df['Combined_Signal'].shift(1).dropna()))
        hit_ratio = hits / len(strategy_returns)
        
        return {
            'Annual Return': annual_return,
            'Annual Volatility': annual_vol,
            'Sharpe Ratio': sharpe_ratio,
            'Max Drawdown': max_drawdown,
            'Hit Ratio': hit_ratio
        }

    def run_strategy(self) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Run the combined trading strategy using sliding window approach."""
        print("Starting combined trading strategy with sliding window...")
        self.get_market_data()
        
        all_signals = []
        all_metrics = []
        
        # Slide the window across the dataset
        for start_idx in range(self.window_size, len(self.data), self.step_size):
            end_idx = start_idx + self.window_size
            if end_idx > len(self.data):
                break
                
            # Generate combined signal for the current window
            signals_df = self.generate_combined_signal(start_idx, end_idx)
            metrics = self.calculate_metrics(signals_df)
            
            all_signals.append(signals_df)
            all_metrics.append(metrics)
        
        # Combine all results from sliding windows
        all_signals_df = pd.concat(all_signals, axis=0)
        combined_metrics = {
            'Annual Return': np.mean([metric['Annual Return'] for metric in all_metrics]),
            'Annual Volatility': np.mean([metric['Annual Volatility'] for metric in all_metrics]),
            'Sharpe Ratio': np.mean([metric['Sharpe Ratio'] for metric in all_metrics]),
            'Max Drawdown': np.mean([metric['Max Drawdown'] for metric in all_metrics]),
            'Hit Ratio': np.mean([metric['Hit Ratio'] for metric in all_metrics]),
        }
        
        # Create visualizer and generate simplified plot
        visualizer = StrategyVisualizer(all_signals_df, self.data, combined_metrics)
        visualizer.plot_signals_performance()
        
        return all_signals_df, combined_metrics

def main():
    # Initialize strategy with sliding window
    strategy = CombinedTradingStrategy(
        symbol='^GSPC',
        start_date='2000-01-01',
        end_date='2023-12-31',
        weights={'lstm': 0.4, 'hmm': 0.3, 'sma': 0.3},
        window_size=252,  # Set window size (e.g., 1 year of trading days)
        step_size=1  # Slide window one day at a time
    )
    
    # Run strategy
    signals, metrics = strategy.run_strategy()
    
    # Print performance metrics
    print("\nStrategy Performance:")
    for metric, value in metrics.items():
        if metric in ['Annual Return', 'Annual Volatility', 'Max Drawdown']:
            print(f"{metric}: {value:.2f}%")
        elif metric == 'Hit Ratio':
            print(f"{metric}: {value:.2%}")
        else:
            print(f"{metric}: {value:.2f}")

if __name__ == "__main__":
    main()
