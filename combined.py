import numpy as np
import pandas as pd
from lstm import get_lstm_signal
from sma import get_sma_signal
from hmm import get_hmm_signal
import matplotlib.pyplot as plt
import yfinance as yf

def align_signals(regime_signal, lstm_signal_series, sma_signal_series):
    # Check if regime_signal is a DataFrame and flatten its columns if necessary
    #print("Checking the type of regime_signal:")
    #print(f"Type of regime_signal: {type(regime_signal)}")
    
    if isinstance(regime_signal, pd.DataFrame):
        #print("Columns in HMM Data (Regime signal) before flattening:")
        #print(regime_signal.columns)
        
        # Flatten multi-index columns
        regime_signal.columns = ['_'.join(col).strip() for col in regime_signal.columns.values]
        
        #print("Columns in HMM Data (Regime signal) after flattening:")
        #print(regime_signal.columns)
    else:
        print("regime_signal is not a DataFrame, it's a Series.")
    
    # Print the index of each dataset to check if they align
    #print("\n--- Indices ---")
    #print("HMM Data (Regime signal) Index:")
    #print(regime_signal.index)
    
    #print("LSTM Signal Series Index:")
    #print(lstm_signal_series.index)
    
    #print("SMA Signal Series Index:")
    #print(sma_signal_series.index)
    
    # Checking the first few rows of each signal before combining them
    #print("\n--- Sample Data ---")
    #print("First 5 rows of regime_signal:")
    #print(regime_signal.head())
    
    #print("First 5 rows of LSTM Signal Series:")
    #print(lstm_signal_series.head())
    
    #print("First 5 rows of SMA Signal Series:")
    #print(sma_signal_series.head())
    
    # Ensure the LSTM signal series has a name
    if lstm_signal_series.name is None:
        lstm_signal_series.name = 'LSTM_Signal'
    
    # Join signals on the date index
    #print("\nJoining signals...")
    combined_data = regime_signal.join(sma_signal_series, how='inner', rsuffix='_SMA')
    #print("After joining regime_signal and sma_signal_series:")
    #print(combined_data.head())
    
    combined_data = combined_data.join(lstm_signal_series, how='inner', rsuffix='_LSTM')
    #print("After joining all signals (including lstm_signal_series):")
    #print(combined_data.head())
    
    # Print the final combined data's shape and columns
    #print("\n--- Final Combined Data ---")
    #print(f"Shape of combined data: {combined_data.shape}")
    #print("Columns of combined data:")
    print(combined_data.columns)
    
    return combined_data
def generate_trade_signals(combined_data, signal_weights=None):
    """
    Generate Buy and Sell signals based on a weighted combination of signals
    and market regimes (Bull/Bear) from the HMM model.

    :param combined_data: DataFrame with columns ('Signal', 'LSTM_Signal', 'Regime_')
    :param signal_weights: Dictionary of weights for the signals (e.g., {'Signal': 0.5, 'LSTM_Signal': 0.5})

    :return: DataFrame with 'Buy_Signal' and 'Sell_Signal' columns
    """

    # Default signal weights if none are provided
    if signal_weights is None:
        signal_weights = {'Signal': 0.5, 'LSTM_Signal': 0.5}

    # Normalize weights to ensure they sum to 1
    total_weight = sum(signal_weights.values())
    signal_weights = {k: v / total_weight for k, v in signal_weights.items()}

    # Calculate the weighted score for each signal
    combined_data['Weighted_Score'] = (
        signal_weights.get('Signal', 0) * combined_data['Signal'] +
        signal_weights.get('LSTM_Signal', 0) * combined_data['LSTM_Signal']
    )

    # Apply market regime filtering based on HMM 'Regime_'
    # In a 'Bull' market, we might want to give more weight to Buy signals
    # In a 'Bear' market, we might want to give more weight to Sell signals

    # Define additional weight adjustment based on the market regime
    combined_data['Regime_Adjustment'] = combined_data['Regime_'].map({
        1: 1.5,    # Bull market: stronger buy signal
        -1: -1.5,  # Bear market: stronger sell signal
        0: 1       # Neutral market: no adjustment
    }).fillna(1)  # Default to neutral adjustment if regime is NaN

    # Adjust the weighted score based on the market regime
    combined_data['Adjusted_Weighted_Score'] = combined_data['Weighted_Score'] * combined_data['Regime_Adjustment']

    # Generate Buy and Sell signals based on the adjusted weighted score
    combined_data['Buy_Signal'] = combined_data['Adjusted_Weighted_Score'] > 0
    combined_data['Sell_Signal'] = combined_data['Adjusted_Weighted_Score'] < 0

    # Handle edge cases where the signals are close to zero (small fluctuations)
    combined_data['Buy_Signal'] = combined_data['Buy_Signal'] | (combined_data['Adjusted_Weighted_Score'] > 0.1)
    combined_data['Sell_Signal'] = combined_data['Sell_Signal'] | (combined_data['Adjusted_Weighted_Score'] < -0.1)

    # Optional: Print the first few rows for debugging
    print("Generated Buy/Sell signals based on weighted scores:\n", combined_data[['Buy_Signal', 'Sell_Signal']].head())

    return combined_data






def backtest_strategy(combined_data):
    """
    Backtest the strategy using the generated signals and calculate performance metrics like the Sharpe ratio.
    """
    # Initialize position and returns columns
    combined_data['Position'] = 0
    combined_data['Position'] = np.where(combined_data['Buy_Signal'] == 1, 1, combined_data['Position'])
    combined_data['Position'] = np.where(combined_data['Sell_Signal'] == 1, -1, combined_data['Position'])
    
    # Debugging: Check unique values in Position
    print("Unique values in 'Position':", combined_data['Position'].unique())
    
    # Calculate daily returns of the strategy
    combined_data['Strategy_Returns'] = combined_data['Position'].shift(1) * combined_data['Log_Returns_']
    
    # Debugging: Check for any NaN values or extreme values in Strategy_Returns
    print("Strategy_Returns summary:", combined_data['Strategy_Returns'].describe())
    
    # Calculate the cumulative returns of the strategy
    combined_data['Cumulative_Strategy_Returns'] = (1 + combined_data['Strategy_Returns']).cumprod()
    
    # Debugging: Check cumulative returns
    print("Cumulative returns summary:", combined_data['Cumulative_Strategy_Returns'].tail())
    
    # Calculate the Sharpe ratio: Assuming risk-free rate is 0, so it's just the mean return / std deviation
    mean_return = combined_data['Strategy_Returns'].mean()
    std_return = combined_data['Strategy_Returns'].std()
    
    if std_return == 0:  # If the standard deviation is zero, Sharpe ratio cannot be calculated
        print("Warning: Standard deviation of strategy returns is zero. Cannot calculate Sharpe ratio.")
        sharpe_ratio = np.nan
    else:
        sharpe_ratio = mean_return / std_return * np.sqrt(252)  # Annualized Sharpe ratio
    
    print(f"Sharpe Ratio: {sharpe_ratio}")
    
    return combined_data, sharpe_ratio


def get_sp500_data(start_date, end_date):
    """
    Fetch historical S&P 500 data from Yahoo Finance.
    """
    sp500 = yf.download('^GSPC', start=start_date, end=end_date)
    sp500['Log_Returns'] = np.log(sp500['Adj Close'] / sp500['Adj Close'].shift(1))
    sp500['Cumulative_Returns'] = (1 + sp500['Log_Returns']).cumprod()
    return sp500

def plot_results_vs_sp500(combined_data, sp500_data):
    """
    Plot the cumulative returns of the strategy against the S&P 500.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(combined_data['Cumulative_Strategy_Returns'], label='Strategy Returns')
    plt.plot(sp500_data['Cumulative_Returns'], label='S&P 500 Returns', color='orange')
    plt.title('Strategy Cumulative Returns vs. S&P 500')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Returns')
    plt.legend()
    plt.show()

def main():
    # Fetch LSTM signals
    print("Fetching LSTM signal...")
    lstm_signal_series, lstm_test_preds, lstm_y_test_actual = get_lstm_signal()

    # print(lstm_signal_series)

    data, hidden_states, bull_state, bear_state = get_hmm_signal()
    # print(data['Regime'])  # hidden states signals

    sma_signal_series = get_sma_signal()
    #print(sma_signal_series)

    # Align signals
    combined_data = align_signals(data, lstm_signal_series, sma_signal_series)

    # Generate Buy and Sell signals
    combined_data = generate_trade_signals(combined_data)
    
    # Backtest the strategy and calculate Sharpe ratio
    combined_data, sharpe_ratio = backtest_strategy(combined_data)
    
     # Fetch S&P 500 data for comparison (same date range as your data)
    start_date = combined_data.index.min().strftime('%Y-%m-%d')
    end_date = combined_data.index.max().strftime('%Y-%m-%d')
    sp500_data = get_sp500_data(start_date, end_date)

    # Plot the results against S&P 500
    plot_results_vs_sp500(combined_data, sp500_data)

    # Print the Sharpe ratio
    print(f"\nSharpe Ratio: {sharpe_ratio:.4f}")

    # Print the Sharpe ratio
    print(f"\nSharpe Ratio: {sharpe_ratio:.4f}")
     

if __name__ == "__main__":
    main()