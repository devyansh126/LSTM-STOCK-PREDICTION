import yfinance as yf
import pandas as pd
import os

def fetch_data(ticker, start_date, end_date, file_path):
    """Fetches stock data from Yahoo Finance and saves it as a CSV."""
    if not os.path.exists(file_path):
        print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
        try:
            df = yf.download(ticker, start=start_date, end=end_date)
            if df.empty:
                print(f"Warning: No data downloaded for {ticker}. The DataFrame is empty.")
                return
            df.to_csv(file_path)
            print(f"Data saved to {file_path}")
        except Exception as e:
            print(f"Could not download data: {e}")
    else:
        print(f"Data file already exists at {file_path}. Skipping download.")

if __name__ == '__main__':
    # --- Configuration ---
    TICKER = 'AAPL'
    START_DATE = '2015-01-01'
    END_DATE = pd.Timestamp.now().strftime('%Y-%m-%d')
    # Corrected path relative to the project root
    DATA_DIR = 'data'
    FILE_PATH = f'{DATA_DIR}/{TICKER}.csv'
    
    # Create data directory if it doesn't exist
    os.makedirs(DATA_DIR, exist_ok=True)
    
    fetch_data(TICKER, START_DATE, END_DATE, FILE_PATH)