import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def fetch_data(ticker="^GSPC", start="2010-01-01"):
    """
    Fetches historical data using yfinance.
    """
    print(f"Fetching data for {ticker}...")
    df = yf.download(ticker, start=start)
    # yfinance returns a MultiIndex if multiple tickers or sometimes just because.
    # Let's ensure it's a simple index.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[['Close']].rename(columns={'Close': 'target'})
    return df

def engineer_features(df):
    """
    Creates features: lags and moving averages.
    """
    print("Engineering features...")
    df = df.copy()

    # Lags
    for i in [1, 2, 3, 5, 10]:
        df[f'lag_{i}'] = df['target'].shift(i)

    # Moving Averages
    for window in [5, 20, 50]:
        df[f'ma_{window}'] = df['target'].shift(1).rolling(window=window).mean()

    # Drop rows with NaN values resulting from shifts/rolling
    df = df.dropna()
    return df

def train_and_evaluate(df):
    """
    Trains and compares Ridge, Lasso, and ElasticNet using TimeSeriesSplit.
    """
    print("Training models...")
    X = df.drop(columns=['target'])
    y = df['target']

    # Split: 80% train, 20% test (strict temporal split)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {
        'Ridge': Ridge(),
        'Lasso': Lasso(),
        'ElasticNet': ElasticNet()
    }

    params = {
        'Ridge': {'model__alpha': [0.1, 1.0, 10.0, 100.0]},
        'Lasso': {'model__alpha': [0.1, 1.0, 10.0, 100.0]},
        'ElasticNet': {'model__alpha': [0.1, 1.0, 10.0], 'model__l1_ratio': [0.2, 0.5, 0.8]}
    }

    tscv = TimeSeriesSplit(n_splits=5)
    best_models = {}
    results = []

    for name, model in models.items():
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])

        grid = GridSearchCV(pipeline, params[name], cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        best_models[name] = best_model

        # Evaluate on test set
        y_pred = best_model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append({
            'Model': name,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'Best Params': str(grid.best_params_)
        })

    results_df = pd.DataFrame(results)
    print("\nModel Comparison Results:")
    print(results_df)

    # Select winner
    winner_name = results_df.sort_values('RMSE').iloc[0]['Model']
    winner_model = best_models[winner_name]
    print(f"\nWinner: {winner_name}")

    return winner_model, winner_name, results_df, X_test, y_test

def forecast_future(model, df, end_date="2027-12-31"):
    """
    Performs autoregressive forecasting with stochastic shocks.
    """
    print(f"Forecasting until {end_date}...")

    # Calculate residual standard deviation from the whole dataset (or just test set as requested)
    # The prompt says: "usando la desviación estándar exacta de los residuos del conjunto de prueba"
    X = df.drop(columns=['target'])
    y = df['target']

    # We need to re-evaluate on test set to get residuals
    split_idx = int(len(df) * 0.8)
    X_test = X.iloc[split_idx:]
    y_test = y.iloc[split_idx:]
    y_pred_test = model.predict(X_test)
    residuals = y_test - y_pred_test
    residual_std = np.std(residuals)
    print(f"Calibrated residual std (stochastic shock scale): {residual_std:.4f}")

    # Prepare for forecasting
    last_date = df.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), end=end_date, freq='B')

    forecast_df = pd.DataFrame(index=future_dates, columns=['forecast', 'lower_ci', 'upper_ci'])

    # Initial history for features
    history = df['target'].copy()

    for current_date in future_dates:
        # Create features for the current step
        feat_dict = {}
        # Lags
        for i in [1, 2, 3, 5, 10]:
            feat_dict[f'lag_{i}'] = history.iloc[-i]

        # Moving Averages
        for window in [5, 20, 50]:
            feat_dict[f'ma_{window}'] = history.iloc[-window:].mean()

        X_curr = pd.DataFrame([feat_dict])

        # Predict
        pred_base = model.predict(X_curr)[0]

        # Stochastic shock
        shock = np.random.normal(0, residual_std)
        pred_with_shock = pred_base + shock

        # Save results
        forecast_df.loc[current_date, 'forecast'] = pred_with_shock
        forecast_df.loc[current_date, 'lower_ci'] = pred_base - 1.96 * residual_std
        forecast_df.loc[current_date, 'upper_ci'] = pred_base + 1.96 * residual_std

        # Update history
        history = pd.concat([history, pd.Series([pred_with_shock], index=[current_date])])

    return forecast_df, residuals

def export_to_excel(results_df, X_test, y_test, model, forecast_df, filename="financial_forecast_ecosystem.xlsx"):
    """
    Exports the forecasting ecosystem to a multi-tab Excel file with executive formatting.
    """
    print(f"Exporting results to {filename}...")

    # Prepare backtesting data
    y_pred_test = model.predict(X_test)
    backtest_df = pd.DataFrame({
        'Actual': y_test,
        'Predicted': y_pred_test,
        'Error': y_test - y_pred_test
    }, index=y_test.index)

    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
        # 1. Model Metrics
        results_df.to_excel(writer, sheet_name='Model Metrics', index=False)

        # 2. Backtesting
        backtest_df.to_excel(writer, sheet_name='Backtesting')

        # 3. Projections
        forecast_df.to_excel(writer, sheet_name='Projections')

        # Formatting
        workbook = writer.book
        header_format = workbook.add_format({
            'bold': True,
            'text_wrap': True,
            'valign': 'top',
            'fg_color': '#D7E4BC',
            'border': 1
        })

        money_format = workbook.add_format({'num_format': '#,##0.00'})
        percent_format = workbook.add_format({'num_format': '0.00%'})

        for sheet in ['Model Metrics', 'Backtesting', 'Projections']:
            worksheet = writer.sheets[sheet]
            # Set columns width and formats
            if sheet == 'Model Metrics':
                worksheet.set_column('A:A', 15)
                worksheet.set_column('B:D', 12, money_format)
                worksheet.set_column('E:E', 40)
            elif sheet == 'Backtesting':
                worksheet.set_column('A:A', 15)
                worksheet.set_column('B:D', 15, money_format)
            elif sheet == 'Projections':
                worksheet.set_column('A:A', 15)
                worksheet.set_column('B:D', 15, money_format)

    print("Export complete.")

if __name__ == "__main__":
    data = fetch_data()
    featured_data = engineer_features(data)
    winner_model, winner_name, results_df, X_test, y_test = train_and_evaluate(featured_data)
    forecast_df, residuals = forecast_future(winner_model, featured_data)
    export_to_excel(results_df, X_test, y_test, winner_model, forecast_df)
