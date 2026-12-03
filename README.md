## **Production-Grade Intelligent Stock Return Forecasting Pipeline**

### **OVERVIEW**

A production-grade end-to-end stock return forecasting project designed to demonstrate quantitative finance, machine learning, software engineering, MLOps and deployment best practices.

The project builds a complete forecasting pipeline from raw market data acquisition to model deployment using free and open-source technologies.

Key objectives include:

- Reliable financial data ingestion
- Reproducible research workflows
- Time-series forecasting
- Machine learning model development
- Testing and validation
- API deployment with FastAPI
- Continuous Integration and Continuous Deployment (CI/CD)
- GitHub Actions automation
- Production-quality software engineering practices

### **PROJECT GOALS**
The aim of the project is to demonstrate skills across multiple disciplines including:

*Quantitative Finance*
- Stock return forecasting
- Financial data preprocessing
- Market behavior analysis
- Backtesting methodologies

*Data Science*
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Statistical Validation
- Forecast Evaluation

*Machine Learning*
- Baseline forecasting models
- Tree-based ensemble models
- Explainable AI (XAI)
- Model comparison and optimization

*Software Engineering*
- Modular project architecture
- Automated testing
- Reusable data pipelines
- Configuration-driven workflows

*MLOps*
- Experiment reproducibility
- GitHub Actions
- Automated retraining
- Model deployment

### **DATA INGESTION**

This establishes a reliable and reusable data acquisition pipeline for acquiring the market data from Yahoo Finance. The objective is aim to:

- Download historical stock market data
- Standardize datasets
- Implement local caching
- Validate downloaded data
- Build automated tests
- Create command-line execution scripts

#### **Data Ingestion Components**

##### *Data Loader*
```bash
src/stock_forecast_project/data_loader.py
```
Responsibilities
- Download stock market data from Yahoo Finance
- Standardize column names
- Validate downloaded datasets
- Handle local caching
- Return analysis-ready DataFrames

```bash
# PRIMARY FUNCTION
TICKER = "MSFT"

load_stock_data(ticker=TICKER)

# IMPLEMENTING ON THE MODULES
from stock_forecast_project.data_loader import (load_stock_data)

df = load_stock_data(ticker=TICKER)
```

##### *Command-Line Pipeline*
```bash
scripts/download_data.py
This allows downloading market data directly from the terminal

Run on Terminal:
python scripts/download_data.py --ticker MSFT

Force Refresh:
python scripts/download_data.py --ticker MSFT --refresh
```

##### *Local Cache*

The downloaded datasets are stored locally as parquet files.

![alt text](figures/cache.png)

Benefits
- Faster repeated execution
- Reduced API calls
- Improved reproducibility
- Efficient storage

##### *Automated Testing*
```bash
tests/test_data_loader.py
```
The data ingestion test implemented include:
- DataFrame validation
- Dataset non-emptiness
- Required columns validation
- Ticker validation
- Cache generation validation
- Datetime validation
- Duplicate-date validation

```bash
# Executing test for data ingestion
run: pytest -v

OR

run: pytest

OR

run: pytest tests/

# OUTPUT
```
======================================= test session starts ==================================
![alt text](figures/test_data_ingestion.png)

##### *Data Schema*
The ingestion pipeline returns standardized data with the following structure:

**Column**  |  **Description**

- date - Trading date

- open - Opening price

- high - Highest traded price

- low - Lowest traded price

- close - Closing price

- adj_close - Adjusted closing price

- volume - Trading volume

- ticker - Stock ticker symbol

###### **Example**

![alt text](figures/sample_data.png)


### **EXPLORATORY DATA ANALYSIS (EDA) ✅**

The objective of the EDA is to understand the statistical properties of stock market returns before feature engineering and predictive modeling.

Rather than immediately building machine learning models, the EDA investigates whether the underlying financial time series contains characteristics that can support forecasting.

The analysis focuses on:

- Price evolution
- Return behavior
- Return distributions
- Statistical properties
- Volatility dynamics
- Stationarity
- Autocorrelation
- Calendar effects
- Early forecasting insights

##### **Data Selection Strategy**

Although the entire historical dataset is downloaded and cached from Yahoo Finance, only the most recent 10 years of data are used for the project and analysis.

Why Use a 10-Year Window?

The Financial markets evolve continuously and using very old historical observations may introduce:

- Obsolete market behaviors
- Structural breaks
- Different monetary policy regimes
- Technology-driven market shifts
- Changes in trading behavior

To improve relevance and realism, the study uses a rolling 10-year window ending at the latest available trading date and this approach better reflects the environment in which future forecasts will be generated.

##### **Stock Return Construction**
Forecasting is based on stock returns rather than raw prices and the daily stock returns are calculated from the adjusted closing prices.

**Why Adjusted Close?**

Adjusted closing prices account for:

- Stock splits
- Dividend payments
- Corporate actions

This produces economically meaningful return calculations and avoids distorted performance estimates.

##### **Price Analysis and Return Analysis**

The price analysis investigate long-term evolution while the stock return analysis understand the behavior of daily returns.

![alt text](figures/price_analysis.png)

**Key Findings on Price Analysis**

- Strong long-term upward trend observed.
- Multiple market drawdowns identified.
- Series exhibits clear non-stationary behavior.
- Raw prices are unsuitable for direct forecasting.

**Key Findings on Stock return Analysis**

![alt text](figures/stock_report.png)

- Returns fluctuate around zero.
- Large positive and negative shocks occur.
- Extreme market events are clearly visible.
- Return behavior differs significantly from price behavior.

**Distribution Analysis**
In the analysis, the following statistical measures computed include: `Mean`, `Standard Deviation`, `Skewness`, `Kurtosis`.

![alt text](figures/stock_return_distribution.png)

**Key Findings using Distribution Analysis**
- Return distribution is asymmetric.
- Heavy tails are present.
- Extreme returns occur more frequently than predicted under a normal distribution.

Implication: Financial return distributions deviate significantly from a normal (Gaussian) distribution.

**Normality Testing**
###### **Jarque-Bera Test**: The Jarque-Bera test evaluates whether returns follow a normal distribution.

**H0**: Stock Returns are normally distributed
**H1**: Stock returns are not normally distributed.

*Findings*: p_value < 0.05: Reject the null hypothesis. Conclusion: Stock returns do not follow a normal distribution.

**Volatility Analysis**
Investigate market risk and volatility dynamics on 20-day rolling window.

![alt text](figures/20_day_rolling.png)

**Key Findings on volatility analysis**
- Volatility clustering is present.
- High-volatility periods occur in bursts.
- Calm periods are followed by calm periods.
- Turbulent periods are followed by turbulent periods.

Implication: Volatility is persistent and time-varying.

##### **Stationarity Analysis**
###### **Augmented Dickey-Fuller (ADF) Test**: The ADF test evaluates whether a unit root exists within the time series.

**ADF Test on Adjusted Prices**

**H0**: Series contains a unit root.
**H1**: Series is stationary

*Findings*: p_value > 0.05: Fail to Reject the null hypothesis. Conclusion: Adjusted prices are non-stationary.

**ADF Test on Stock Returns**

**H0**: Series contains a unit root.
**H1**: Series is stationary

*Findings*: p_value > 0.05: Reject the null hypothesis. Conclusion: Stock Returns are stationary. This validates the central modeling assumption of the project.

##### **Autocorrelation Analysis**

*Objective*: Determine whether past returns contain predictive information.

*Methods*:
- Autocorrelation Function (ACF)
- Partial Autocorrelation Function (PACF)
- Ljung-Box Test

**ACF Analysis**: This measures correlation between stock returns and historical lags.

![alt text](figures/acf.png)

**PACF Analysis**: This measures direct correlation after controlling for intermediate lags.

![alt text](figures/pacf.png)

*Findings*:
- Most correlations are weak.
- Some lag structures may contain exploitable information.
- Evidence supports engineering lag-based features.

**LJUNG-BOX TEST**
The Ljung-Box test evaluates whether returns behave like white noise.

**H0**: No autocorrelation exists.
**H1**: Autocorrelation exists.

Interpretation: if p_value < 0.05, evidence of autocorrelation exists otherwise no autocorrelation.

##### **Calender Effects**
Investigate potential day-of-week and average stock returns grouped by day_of_week.

![alt text](figures/calender_effect.png)

*Findings*: Small differences in average returns exist between trading days and these effects may become useful engineered features in later stages.

##### **Correlation Analysis**

*Variable Examined*: `open`, `high`, `low`, `close`, `adj_close`, `volume`

###### *Visualization*: Correlation heatmap

![alt text](figures/corr_analysis.png)

*Findings*:
- Price variables exhibit strong positive relationships.
- Volume may contain complementary information.
- Additional feature engineering is required to extract predictive signals.


### **FEATURE ENGINEERING ✅**


### **BASELINE FORECASTING MODELS**

##### **Objective**
Establish benchmark forecasts that every future ML model must outperform.
A model is useful only if: ML Model Performance > Baseline Performance. Without baselines, model evaluation becomes meaningless.

**Baselines Considered**
Model 1: Persistence Forecast
- Prediction: Tommorrow Stock Return = Today's Stock Return
- Mathematically:
$$ y_{t+1} = r_{t} $$

Model 2: Historical Mean Forecast
- Prediction: Tomorrow Stock Return = Average Historical Stock Return
- Mathematically:
$$ y_{t+1} = mean_(stock_return) $$

Model 3: Rolling Mean Forecast
- Prediction: Tomorrow Stock Return = Average Recent Stock Return

###### **SUMMARY**
The Historical Mean Baseline was selected as the primary benchmark because it achieved the lowest MAE (0.01245), lowest RMSE (0.01864), and best R² (-0.0014) among all baseline models.

Although the Persistence Baseline achieved the highest directional accuracy (54.1%), its prediction errors were substantially larger. All future machine learning models must outperform the Historical Mean Baseline across MAE, RMSE, and R² to be considered successful.
















### PROJECT STRUCTURE
```bash
stock-return-forecasting/

├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── cache/
│
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_baseline_model.ipynb
│   ├── 05_ml_models.ipynb
│   ├── 06_backtesting.ipynb
│   ├── 07_forecasting.ipynb
│   └── 08_error_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── data_loader.py
│   │   └── preprocessing.py
│   │
│   ├── features/
│   │   ├── returns.py
│   │   ├── lag_features.py
│   │   ├── rolling_features.py
│   │   └── technical_indicators.py
│   │
│   ├── models/
│   │   ├── baseline.py
│   │   ├── random_forest.py
│   │   ├── xgboost_model.py
│   │   ├── lightgbm_model.py
│   │   └── catboost_model.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── backtesting.py
│   │
│   ├── forecasting/
│   │   └── predict.py
│   │
│   └── api/
│       └── schemas.py
│
├── models/
│   ├── baseline/
│   ├── random_forest/
│   ├── xgboost/
│   ├── lightgbm/
│   └── catboost/
│
├── reports/
│   ├── figures/
│   └── results/
│
├── tests/
│   ├── test_loader.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_metrics.py
│
├── scripts/
│   ├── download_data.py
│   ├── build_features.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── forecast.py
│
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── fastapi_app.py
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── tests.yml
│       └── retrain.yml
│
├── pyproject.toml
├── uv.lock
├── README.md
├── .gitignore
└── Makefile
```