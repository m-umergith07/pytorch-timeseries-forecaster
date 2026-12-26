PyTorch Neural Network Time-Series Forecaster

A deep learning time-series forecasting project implementing a Long Short-Term Memory (LSTM) neural network in PyTorch to model sequential patterns in annual macroeconomic inflation data.

Overview

Sequential deep learning architectures capture non-linear temporal dependencies across multi-year horizons. This project transforms historical CPI inflation series into sliding time windows, trains a custom PyTorch LSTM module, and evaluates out-of-sample forecasting performance.

Architecture & Workflow

• Data Preprocessing: Scales raw inflation observations with MinMaxScaler and constructs 3-year sliding lookback windows.
• Neural Network Architecture: Single-layer PyTorch nn.LSTM (32 hidden units) followed by a fully connected linear output layer.
• Training Setup: Optimized over 150 epochs using Mean Squared Error (MSE) loss and the Adam optimizer.
• Visualization: Plots the epoch-by-epoch training convergence curve alongside actual vs. predicted out-of-sample inflation rates.

How to Run

1. Install dependencies:
pip install torch pandas numpy pandas-datareader scikit-learn matplotlib
2. Open pytorch_timeseries_forecaster.ipynb in Jupyter Notebook or Google Colab and run all cells.
