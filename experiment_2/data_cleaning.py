#!/usr/bin/env python3
"""
Data Cleaning Script for Business Report Dataset
Experiment 2: Data Profiling, Cleaning & Feature Engineering

This script performs comprehensive data cleaning including:
- Data type conversions
- Currency and percentage symbol removal
- Outlier treatment
- Date parsing
- Column standardization
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
import os
import re

def load_data(filepath):
    """Load the raw data"""
    print("📂 Loading raw data...")
    df = pd.read_csv(filepath)
    print(f"✅ Loaded {len(df)} records with {len(df.columns)} columns")
    return df

def clean_column_names(df):
    """Clean and standardize column names"""
    print("🏷️  Cleaning column names...")

    # Manual column name cleaning function
    def clean_column_name(col):
        # Convert to lowercase
        col = col.lower()
        # Replace spaces and special characters with underscores
        col = re.sub(r'[^\w\s]', '', col)
        col = re.sub(r'\s+', '_', col)
        # Remove multiple underscores
        col = re.sub(r'_+', '_', col)
        # Remove leading/trailing underscores
        col = col.strip('_')
        return col

    # Clean all column names
    df_clean = df.copy()
    df_clean.columns = [clean_column_name(col) for col in df.columns]

    # Manual renaming for better readability
    column_mapping = {
        'ordered_product_sales': 'sales_amount',
        'ordered_product_sales_b2b': 'sales_amount_b2b',
        'units_ordered': 'units_ordered',
        'units_ordered_b2b': 'units_ordered_b2b',
        'total_order_items': 'total_order_items',
        'total_order_items_b2b': 'total_order_items_b2b',
        'units_refunded': 'units_refunded',
        'refund_rate': 'refund_rate',
        'feedback_received': 'feedback_received',
        'negative_feedback_received': 'negative_feedback_received',
        'received_negative_feedback_rate': 'negative_feedback_rate',
        'a_to_z_claims_granted': 'claims_granted',
        'claims_amount': 'claims_amount'
    }

    df_clean = df_clean.rename(columns=column_mapping)
    print("✅ Column names standardized")
    return df_clean

def clean_currency_columns(df):
    """Clean currency columns by removing $ symbols and converting to float"""
    print("💰 Cleaning currency columns...")

    currency_columns = ['sales_amount', 'sales_amount_b2b', 'claims_amount']

    for col in currency_columns:
        if col in df.columns:
            # Remove $ symbols and convert to float
            df[col] = df[col].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
            print(f"   ✅ Cleaned {col}: {df[col].dtype}")

    return df

def clean_percentage_columns(df):
    """Clean percentage columns by removing % symbols and converting to float"""
    print("📊 Cleaning percentage columns...")

    percentage_columns = ['refund_rate', 'negative_feedback_rate']

    for col in percentage_columns:
        if col in df.columns:
            # Remove % symbols and convert to float (as decimal)
            df[col] = df[col].astype(str).str.replace('%', '', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
            # Convert percentage to decimal (e.g., 25.00% -> 0.25)
            df[col] = df[col] / 100.0
            print(f"   ✅ Cleaned {col}: {df[col].dtype}")

    return df

def clean_date_column(df):
    """Clean and parse date column"""
    print("📅 Cleaning date column...")

    if 'date' in df.columns:
        # Handle multiple date formats
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

        # Check for any parsing errors
        missing_dates = df['date'].isnull().sum()
        if missing_dates > 0:
            print(f"   ⚠️  Warning: {missing_dates} dates could not be parsed")
            # Fill with forward fill for consecutive missing dates
            df['date'] = df['date'].fillna(method='ffill')

        # Extract additional date features
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek  # 0=Monday, 6=Sunday
        df['day_of_year'] = df['date'].dt.dayofyear
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['quarter'] = df['date'].dt.quarter

        print("   ✅ Date column cleaned and additional features extracted")
    else:
        print("   ⚠️  Warning: No 'date' column found")

    return df

def handle_outliers(df, method='iqr', threshold=1.5):
    """Handle outliers in numeric columns"""
    print("🔍 Handling outliers...")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outlier_summary = {}

    for col in numeric_cols:
        if col in ['year', 'month', 'day', 'day_of_week', 'day_of_year', 'week_of_year', 'quarter']:
            continue  # Skip date-derived columns

        col_data = df[col]

        if method == 'iqr':
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR

            outliers = ((col_data < lower_bound) | (col_data > upper_bound))
            outlier_count = outliers.sum()

            if outlier_count > 0:
                print(f"   📊 {col}: Found {outlier_count} outliers (IQR method)")
                outlier_summary[col] = {
                    'method': 'iqr',
                    'count': int(outlier_count),
                    'percentage': float(outlier_count / len(df) * 100),
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound)
                }

                # Cap outliers at bounds (optional - comment out if not desired)
                # df[col] = np.where(col_data < lower_bound, lower_bound,
                #                   np.where(col_data > upper_bound, upper_bound, col_data))

    return df, outlier_summary

def remove_empty_columns(df):
    """Remove columns with all zeros or constant values"""
    print("🗑️  Removing empty or constant columns...")

    columns_to_remove = []

    for col in df.columns:
        unique_values = df[col].nunique()

        # Remove columns with only one unique value (constants)
        if unique_values <= 1:
            columns_to_remove.append(col)
            print(f"   🗑️  Removing constant column: {col} (value: {df[col].iloc[0]})")

    df_clean = df.drop(columns=columns_to_remove)
    print(f"✅ Removed {len(columns_to_remove)} empty/constant columns")

    return df_clean, columns_to_remove

def validate_data_integrity(df):
    """Validate data integrity after cleaning"""
    print("🔍 Validating data integrity...")

    validation_results = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'data_types': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': int(df.duplicated().sum())
    }

    # Check for negative values in columns that shouldn't have them
    non_negative_cols = ['sales_amount', 'sales_amount_b2b', 'units_ordered', 'units_ordered_b2b',
                        'total_order_items', 'total_order_items_b2b', 'units_refunded',
                        'feedback_received', 'negative_feedback_received', 'claims_granted']

    negative_checks = {}
    for col in non_negative_cols:
        if col in df.columns:
            negatives = (df[col] < 0).sum()
            if negatives > 0:
                negative_checks[col] = int(negatives)

    validation_results['negative_values'] = negative_checks

    # Basic statistical summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        validation_results['numeric_summary'] = df[numeric_cols].describe().to_dict()

    print("✅ Data integrity validation completed")

    return validation_results

def create_data_quality_report(original_df, cleaned_df, outlier_summary, removed_columns, validation_results):
    """Create comprehensive data quality report"""
    print("📊 Creating data quality report...")

    report = {
        'cleaning_summary': {
            'original_shape': list(original_df.shape),
            'cleaned_shape': list(cleaned_df.shape),
            'rows_removed': original_df.shape[0] - cleaned_df.shape[0],
            'columns_removed': len(removed_columns),
            'removed_columns': removed_columns
        },
        'data_types_conversion': {
            'original': original_df.dtypes.to_dict(),
            'cleaned': cleaned_df.dtypes.to_dict()
        },
        'outlier_analysis': outlier_summary,
        'validation_results': validation_results,
        'cleaning_timestamp': datetime.now().isoformat(),
        'cleaning_steps': [
            'Column name standardization',
            'Currency symbol removal and numeric conversion',
            'Percentage symbol removal and decimal conversion',
            'Date parsing and feature extraction',
            'Outlier detection and reporting',
            'Empty/constant column removal',
            'Data integrity validation'
        ]
    }

    return report

def main():
    """Main function to run data cleaning pipeline"""
    print("🧹 Starting Data Cleaning Pipeline for Experiment 2")
    print("=" * 60)

    # File paths
    input_file = "raw_data.csv"
    output_file = "data/cleaned_business_report.csv"
    quality_report_file = "reports/data_cleaning_report.json"

    # Create output directory
    os.makedirs("data", exist_ok=True)

    # Load data
    df = load_data(input_file)
    original_df = df.copy()

    # Step 1: Clean column names
    df = clean_column_names(df)

    # Step 2: Clean currency columns
    df = clean_currency_columns(df)

    # Step 3: Clean percentage columns
    df = clean_percentage_columns(df)

    # Step 4: Clean date column
    df = clean_date_column(df)

    # Step 5: Handle outliers
    df, outlier_summary = handle_outliers(df)

    # Step 6: Remove empty columns
    df, removed_columns = remove_empty_columns(df)

    # Step 7: Validate data integrity
    validation_results = validate_data_integrity(df)

    # Step 8: Create quality report
    quality_report = create_data_quality_report(
        original_df, df, outlier_summary, removed_columns, validation_results
    )

    # Save cleaned data
    df.to_csv(output_file, index=False)
    print(f"✅ Cleaned data saved to: {output_file}")

    # Save quality report
    with open(quality_report_file, 'w') as f:
        json.dump(quality_report, f, indent=2, default=str)
    print(f"✅ Data cleaning report saved to: {quality_report_file}")

    print("\n" + "=" * 60)
    print("🎯 Data Cleaning Summary:")
    print(f"   📊 Original: {original_df.shape[0]} rows, {original_df.shape[1]} columns")
    print(f"   📊 Cleaned:  {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   🗑️  Removed: {len(removed_columns)} columns")
    print(f"   🔍 Outliers: {sum(len(v) for v in outlier_summary.values() if isinstance(v, dict))} detected")
    print("=" * 60)

    print("\n✅ Data cleaning completed successfully!")
    print("📁 Generated files:")
    print(f"   • Cleaned Dataset: {output_file}")
    print(f"   • Quality Report: {quality_report_file}")

if __name__ == "__main__":
    main()
