#!/usr/bin/env python3
"""
Data Profiling Script for Business Report Dataset
Experiment 2: Data Profiling, Cleaning & Feature Engineering

This script performs comprehensive data profiling using ydata-profiling
to detect missing values, outliers, data types, and statistical distributions.
"""

import pandas as pd
from ydata_profiling import ProfileReport
import json
from datetime import datetime
import os

def load_and_initial_check(filepath):
    """Load data and perform initial checks"""
    print("🔍 Loading data and performing initial checks...")

    # Load data
    df = pd.read_csv(filepath)

    print(f"📊 Dataset Shape: {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")
    print("\n📈 Data Types:")
    print(df.dtypes)

    print("\n🔢 Basic Statistics:")
    print(df.describe())

    print("\n❓ Missing Values Check:")
    missing_data = df.isnull().sum()
    print(missing_data[missing_data > 0])

    return df

def generate_comprehensive_profile(df, output_path):
    """Generate comprehensive profiling report"""
    print("\n📋 Generating comprehensive profiling report...")

    # Create profile report
    profile = ProfileReport(
        df,
        title="Business Report Dataset - Comprehensive Profile",
        html={
            'style': {'full_width': True}
        },
        correlations={
            'pearson': {'calculate': True},
            'spearman': {'calculate': True},
            'kendall': {'calculate': True},
            'phi_k': {'calculate': True},
            'cramers': {'calculate': True}
        },
        interactions={
            'continuous': True
        },
        missing_diagrams={
            'heatmap': True,
            'dendrogram': True,
            'matrix': True
        },
        duplicates={
            'head': 10
        }
    )

    # Save HTML report
    profile.to_file(output_path)
    print(f"✅ HTML Profile Report saved to: {output_path}")

    return profile

def analyze_data_quality(df):
    """Analyze data quality issues"""
    print("\n🔍 Analyzing data quality issues...")

    quality_report = {}

    # Missing values analysis
    missing_values = df.isnull().sum()
    missing_percentages = (missing_values / len(df)) * 100

    quality_report['missing_values'] = {
        'count': missing_values.to_dict(),
        'percentage': missing_percentages.to_dict()
    }

    # Duplicate analysis
    duplicates = df.duplicated().sum()
    quality_report['duplicates'] = {
        'total_duplicates': duplicates,
        'duplicate_percentage': (duplicates / len(df)) * 100
    }

    # Data type analysis
    quality_report['data_types'] = df.dtypes.to_dict()

    # Numeric columns analysis
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    if len(numeric_cols) > 0:
        quality_report['numeric_analysis'] = {}

        for col in numeric_cols:
            col_data = df[col]
            quality_report['numeric_analysis'][col] = {
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'mean': float(col_data.mean()),
                'median': float(col_data.median()),
                'std': float(col_data.std()),
                'zeros': int((col_data == 0).sum()),
                'negatives': int((col_data < 0).sum()),
                'outliers_iqr': detect_outliers_iqr(col_data)
            }

    # Categorical columns analysis
    categorical_cols = df.select_dtypes(include=['object']).columns
    if len(categorical_cols) > 0:
        quality_report['categorical_analysis'] = {}

        for col in categorical_cols:
            col_data = df[col]
            value_counts = col_data.value_counts()
            quality_report['categorical_analysis'][col] = {
                'unique_values': int(col_data.nunique()),
                'most_common': value_counts.head(5).to_dict(),
                'least_common': value_counts.tail(5).to_dict()
            }

    return quality_report

def detect_outliers_iqr(data):
    """Detect outliers using IQR method"""
    if data.empty:
        return 0

    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = ((data < lower_bound) | (data > upper_bound)).sum()
    return int(outliers)

def analyze_business_patterns(df):
    """Analyze business-specific patterns in the data"""
    print("\n📊 Analyzing business patterns...")

    patterns = {}

    # Date analysis (assuming first column is date)
    date_col = df.columns[0]
    if 'date' in date_col.lower() or 'Date' in date_col:
        try:
            df[date_col] = pd.to_datetime(df[date_col])
            patterns['date_analysis'] = {
                'date_range': {
                    'start': str(df[date_col].min()),
                    'end': str(df[date_col].max())
                },
                'missing_dates': int(df[date_col].isnull().sum()),
                'daily_records': df.groupby(df[date_col].dt.date).size().describe().to_dict()
            }
        except:
            patterns['date_analysis'] = {'error': 'Could not parse date column'}

    # Sales analysis
    sales_cols = [col for col in df.columns if 'sales' in col.lower() or 'revenue' in col.lower()]
    if sales_cols:
        patterns['sales_analysis'] = {}
        for col in sales_cols:
            col_data = df[col]
            # Convert currency strings to float if needed
            if col_data.dtype == 'object':
                try:
                    # Remove currency symbols and convert
                    col_data_numeric = pd.to_numeric(col_data.astype(str).str.replace('[\$,]', '', regex=True), errors='coerce')
                except:
                    col_data_numeric = col_data
            else:
                col_data_numeric = col_data

            patterns['sales_analysis'][col] = {
                'total': float(col_data_numeric.sum()) if not col_data_numeric.empty else 0,
                'average': float(col_data_numeric.mean()) if not col_data_numeric.empty else 0,
                'days_with_sales': int((col_data_numeric > 0).sum()) if not col_data_numeric.empty else 0,
                'zero_sales_days': int((col_data_numeric == 0).sum()) if not col_data_numeric.empty else 0,
                'negative_sales_days': int((col_data_numeric < 0).sum()) if not col_data_numeric.empty else 0
            }

    # Refund analysis
    refund_cols = [col for col in df.columns if 'refund' in col.lower()]
    if refund_cols:
        patterns['refund_analysis'] = {}
        for col in refund_cols:
            col_data = df[col]
            # Handle different data types for refunds
            if col_data.dtype == 'object':
                try:
                    # Remove percentage symbols and convert
                    if 'rate' in col.lower():
                        col_data_numeric = pd.to_numeric(col_data.astype(str).str.replace('[\%,]', '', regex=True), errors='coerce')
                    else:
                        col_data_numeric = pd.to_numeric(col_data.astype(str).str.replace('[\$,]', '', regex=True), errors='coerce')
                except:
                    col_data_numeric = pd.to_numeric(col_data, errors='coerce')
            else:
                col_data_numeric = col_data

            patterns['refund_analysis'][col] = {
                'total_refunds': int(col_data_numeric.sum()) if not col_data_numeric.empty else 0,
                'refund_rate': float((col_data_numeric > 0).sum() / len(col_data_numeric.dropna()) * 100) if not col_data_numeric.empty else 0,
                'average_refund_value': float(col_data_numeric[col_data_numeric > 0].mean()) if not col_data_numeric.empty and (col_data_numeric > 0).any() else 0,
                'max_refund': float(col_data_numeric.max()) if not col_data_numeric.empty else 0
            }

    return patterns

def main():
    """Main function to run data profiling"""
    print("🚀 Starting Data Profiling for Experiment 2")
    print("=" * 50)

    # File paths
    input_file = "raw_data.csv"
    profile_output = "reports/data_profile_report.html"
    quality_output = "reports/data_quality_report.json"
    patterns_output = "reports/business_patterns_report.json"

    # Create reports directory
    os.makedirs("reports", exist_ok=True)

    # Load and initial check
    df = load_and_initial_check(input_file)

    # Generate comprehensive profile
    profile = generate_comprehensive_profile(df, profile_output)

    # Analyze data quality
    quality_report = analyze_data_quality(df)

    # Analyze business patterns
    patterns_report = analyze_business_patterns(df)

    # Save quality report
    with open(quality_output, 'w') as f:
        json.dump(quality_report, f, indent=2, default=str)
    print(f"✅ Data Quality Report saved to: {quality_output}")

    # Save patterns report
    with open(patterns_output, 'w') as f:
        json.dump(patterns_report, f, indent=2, default=str)
    print(f"✅ Business Patterns Report saved to: {patterns_output}")

    print("\n" + "=" * 50)
    print("🎯 Data Profiling Summary:")
    print(f"   📊 Total Records: {len(df)}")
    print(f"   📋 Total Columns: {len(df.columns)}")
    print(f"   🔍 Missing Values: {df.isnull().sum().sum()}")
    print(f"   📋 Duplicates: {df.duplicated().sum()}")
    print("=" * 50)

    print("\n✅ Data profiling completed successfully!")
    print("📁 Generated files:")
    print(f"   • HTML Profile Report: {profile_output}")
    print(f"   • Data Quality Report: {quality_output}")
    print(f"   • Business Patterns Report: {patterns_output}")

if __name__ == "__main__":
    main()
