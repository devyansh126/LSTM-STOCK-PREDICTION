import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
import math

# Import the model builder from our other script
from model import build_lstm_model

# --- Configuration ---
TICKER = 'AAPL'
TIME_STEP = 60 # How many past days of data to use for a prediction

# --- File Paths ---
DATA_PATH = f'data/{TICKER}.csv'
MODEL_PATH = f'models/{TICKER}_lstm_model.h5'
RESULTS_PATH = 'results/'

# --- Create directories if they don't exist ---
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)

# 1. Load and Prepare Data
print("Loading data...")
try:
    # Corrected read_csv to use the first column as the index
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
except FileNotFoundError:
    print(f"Error: Data file not found at {DATA_PATH}. Please run src/data_collection.py first.")
    exit()

# Handle potential case-sensitivity or missing column issues
if 'Close' not in df.columns:
    if 'close' in [c.lower() for c in df.columns]:
        df.rename(columns={col: col.capitalize() for col in df.columns}, inplace=True)
    else:
        raise ValueError(f"The 'Close' column is missing from the data. Available columns are: {list(df.columns)}")

# --- FIX: Ensure 'Close' column is numeric and handle errors ---
# Convert the 'Close' column to a numeric type. Any value that can't be converted will become NaN.
df['Close'] = pd.to_numeric(df['Close'], errors='coerce')

# Remove any rows that have NaN in the 'Close' column.
df.dropna(subset=['Close'], inplace=True)


data = df[['Close']]
if data.shape[1] == 0:
    raise ValueError("Critical Error: Failed to select the 'Close' column after cleaning. The resulting DataFrame is empty.")

dataset = data.values

# 2. Scale and Create Sequences
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

training_data_len = math.ceil(len(dataset) * .8)
train_data = scaled_data[0:int(training_data_len), :]
test_data = scaled_data[training_data_len - TIME_STEP:, :]

def create_sequences(dataset, time_step=1):
    dataX, dataY = [], []
    for i in range(len(dataset) - time_step):
        a = dataset[i:(i + time_step), 0]
        dataX.append(a)
        dataY.append(dataset[i + time_step, 0])
    return np.array(dataX), np.array(dataY)

x_train, y_train = create_sequences(train_data, TIME_STEP)
x_test, y_test_scaled = create_sequences(test_data, TIME_STEP)

x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))
x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

# 3. Build and Train the LSTM Model
print("Building and training model...")
model = build_lstm_model(input_shape=(x_train.shape[1], 1))
model.fit(x_train, y_train, batch_size=32, epochs=50, verbose=1)
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# 4. Make Predictions and Evaluate
print("\nEvaluating model...")
predictions_scaled = model.predict(x_test)
predictions = scaler.inverse_transform(predictions_scaled)
y_test = scaler.inverse_transform(y_test_scaled.reshape(-1, 1))

# Calculate metrics
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f'\nRoot Mean Squared Error (RMSE): {rmse:.2f}')
mae = mean_absolute_error(y_test, predictions)
print(f'Mean Absolute Error (MAE): {mae:.2f}')

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    non_zero_mask = y_true != 0
    return np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100

mape = mean_absolute_percentage_error(y_test, predictions)
print(f'Mean Absolute Percentage Error (MAPE): {mape:.2f}%')

def directional_accuracy(y_true, y_pred):
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    y_true_diff = np.diff(y_true_flat) > 0
    y_pred_diff = np.diff(y_pred_flat) > 0
    min_len = min(len(y_true_diff), len(y_pred_diff))
    return np.mean(y_true_diff[:min_len] == y_pred_diff[:min_len]) * 100

da = directional_accuracy(y_test, predictions)
print(f'Directional Accuracy: {da:.2f}%')

# 5. Visualize and Save Results
print("\nGenerating and saving plot...")
validation_data = data[training_data_len:].copy()
if len(predictions) == len(validation_data):
    validation_data.loc[:, 'Predictions'] = predictions
else:
    validation_data = validation_data.iloc[:len(predictions)]
    validation_data.loc[:, 'Predictions'] = predictions

plt.figure(figsize=(16, 8))
plt.title(f'{TICKER} Model - Prediction vs Actual')
plt.xlabel('Date', fontsize=18)
plt.ylabel('Close Price USD ($)', fontsize=18)
plt.plot(data[:training_data_len]['Close'], label='Train History')
plt.plot(validation_data[['Close', 'Predictions']])
plt.legend(['Train History', 'Actual Value', 'Predictions'], loc='lower right')
plt.grid(True)
plt.savefig(os.path.join(RESULTS_PATH, f'{TICKER}_prediction_plot.png'))
plt.show()

print("\n--- Process Complete ---")
