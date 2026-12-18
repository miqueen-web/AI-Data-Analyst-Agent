# 📊 AI Data Analyst Agent – Intelligent Data Analysis & Automated Insight Generation System

An intermediate-level AI Engineering project built with **Python, Streamlit, Groq API (`openai/gpt-oss-20b`), Pandas, Scikit-learn, Plotly, Matplotlib/Seaborn, and ReportLab**.

## ✨ Key Features

1. **Dataset Upload & Validation (`data_analyzer.py`)**
   - Supports `.csv`, `.xlsx`, and `.xls` files (up to 50 MB).
   - Automatic schema, dtype, missing value, duplicate row, and identifier detection.
2. **Automated Data Cleaning (`data_analyzer.py`)**
   - Non-destructive cleaning (preserves the original dataset).
   - Duplicate removal, configurable missing-value imputation (mean, median, mode, constant, ffill/bfill, drop rows), high-missing column removal, and IQR outlier detection/capping/removal.
   - Before-and-after comparison metrics and CSV export.
3. **Intelligent Tool-Calling AI Agent (`agent.py`)**
   - Powered by Groq API (`openai/gpt-oss-20b`) with controlled multi-step tool calling (max 6 iterations) and strict argument validation (no arbitrary code execution).
   - 9 analytical tools: `get_dataset_summary`, `get_column_information`, `calculate_statistics`, `filter_dataset`, `group_and_aggregate`, `calculate_correlation`, `detect_missing_values`, `identify_outliers`, and `generate_visualization`.
4. **Interactive Data Visualization (`visualization.py`)**
   - 7 Plotly chart types: Bar, Line, Scatter, Histogram, Pie, Box, and Correlation Heatmap.
   - Automatic chart recommendations based on dataset column types, plus HTML/PNG downloads.
5. **Leakage-Free Machine Learning Benchmarking (`ml_engine.py`)**
   - Automated Classification (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) and Regression (Linear Regression, Decision Tree, Random Forest, Gradient Boosting).
   - Train/test split prior to `Pipeline` preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) with identifier exclusion and multi-metric evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix; MAE, RMSE, $R^2$).
6. **Automated PDF Report Generation (`report_generator.py`)**
   - Generates a formatted ReportLab PDF containing dataset info, quality diagnostics, descriptive stats, insights, Matplotlib/Seaborn charts, and ML benchmarks.

## 📁 Project Structure

```text
AI_Data_Analyst_Agent/
├── app.py
├── agent.py
├── data_analyzer.py
├── visualization.py
├── ml_engine.py
├── report_generator.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── sample_data/
│   └── retail_sales_sample.csv
├── uploads/
├── reports/
└── models/
```

## 🚀 Setup & Execution (Windows PowerShell)

1. **Create and activate a virtual environment**
   ```powershell
   cd AI_Data_Analyst_Agent
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your Groq API key**
   Open `.env` (copied from `.env.example`) and set your key:
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```

4. **Run the Streamlit dashboard**
   ```powershell
   streamlit run app.py
   ```
