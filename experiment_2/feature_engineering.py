#!/usr/bin/env python3
"""
Feature Engineering Script for Business Report Dataset
Experiment 2: Data Profiling, Cleaning & Feature Engineering

This script performs advanced feature engineering including:
- Rolling statistics and trends
- Lag features for time series prediction
- Business-specific features (ratios, flags, categories)
- Interaction features
- Seasonal and cyclical features
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
import os

def load_cleaned_data(filepath):
    """Load the cleaned dataset"""
    print("📂 Loading cleaned data...")
    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"✅ Loaded {len(df)} records with {len(df.columns)} columns")
    return df

def create_lag_features(df, columns, lags=[1, 7, 14, 30]):
    """Create lag features for specified columns"""
    print("⏰ Creating lag features...")

    df_featured = df.copy()

    for col in columns:
        if col in df.columns:
            for lag in lags:
                lag_col_name = f"{col}_lag_{lag}d"
                df_featured[lag_col_name] = df_featured[col].shift(lag)
                print(f"   ✅ Created {lag_col_name}")

    return df_featured

def create_rolling_features(df, columns, windows=[7, 14, 30]):
    """Create rolling statistics for specified columns"""
    print("📈 Creating rolling statistics...")

    df_featured = df.copy()

    for col in columns:
        if col in df.columns:
            for window in windows:
                # Rolling mean
                mean_col = f"{col}_roll_mean_{window}d"
                df_featured[mean_col] = df_featured[col].rolling(window=window, min_periods=1).mean()

                # Rolling standard deviation
                std_col = f"{col}_roll_std_{window}d"
                df_featured[std_col] = df_featured[col].rolling(window=window, min_periods=1).std()

                # Rolling sum
                sum_col = f"{col}_roll_sum_{window}d"
                df_featured[sum_col] = df_featured[col].rolling(window=window, min_periods=1).sum()

                print(f"   ✅ Created rolling features for {col} (window: {window}d)")

    return df_featured

def create_business_features(df):
    """Create business-specific features"""
    print("💼 Creating business-specific features...")

    df_featured = df.copy()

    # Sales ratios and percentages
    df_featured['b2b_sales_ratio'] = np.where(
        df_featured['sales_amount'] > 0,
        df_featured['sales_amount_b2b'] / df_featured['sales_amount'],
        0
    )

    df_featured['b2b_units_ratio'] = np.where(
        df_featured['units_ordered'] > 0,
        df_featured['units_ordered_b2b'] / df_featured['units_ordered'],
        0
    )

    # Average order value
    df_featured['avg_order_value'] = np.where(
        df_featured['total_order_items'] > 0,
        df_featured['sales_amount'] / df_featured['total_order_items'],
        0
    )

    df_featured['avg_order_value_b2b'] = np.where(
        df_featured['total_order_items_b2b'] > 0,
        df_featured['sales_amount_b2b'] / df_featured['total_order_items_b2b'],
        0
    )

    # Refund-related features
    df_featured['refund_to_sales_ratio'] = np.where(
        df_featured['sales_amount'] > 0,
        df_featured['units_refunded'] / df_featured['total_order_items'],
        0
    )

    # Feedback features
    df_featured['feedback_to_orders_ratio'] = np.where(
        df_featured['total_order_items'] > 0,
        df_featured['feedback_received'] / df_featured['total_order_items'],
        0
    )

    df_featured['negative_feedback_ratio'] = np.where(
        df_featured['feedback_received'] > 0,
        df_featured['negative_feedback_received'] / df_featured['feedback_received'],
        0
    )

    print("   ✅ Created business ratio features")
    return df_featured

def create_seasonal_features(df):
    """Create seasonal and cyclical features"""
    print("🌤️  Creating seasonal features...")

    df_featured = df.copy()

    # Cyclical encoding for day of week (0-6)
    df_featured['day_of_week_sin'] = np.sin(2 * np.pi * df_featured['day_of_week'] / 7)
    df_featured['day_of_week_cos'] = np.cos(2 * np.pi * df_featured['day_of_week'] / 7)

    # Cyclical encoding for month (1-12)
    df_featured['month_sin'] = np.sin(2 * np.pi * df_featured['month'] / 12)
    df_featured['month_cos'] = np.cos(2 * np.pi * df_featured['month'] / 12)

    # Cyclical encoding for day of year (1-365)
    df_featured['day_of_year_sin'] = np.sin(2 * np.pi * df_featured['day_of_year'] / 365.25)
    df_featured['day_of_year_cos'] = np.cos(2 * np.pi * df_featured['day_of_year'] / 365.25)

    # Week of year cyclical encoding
    df_featured['week_sin'] = np.sin(2 * np.pi * df_featured['week_of_year'] / 52)
    df_featured['week_cos'] = np.cos(2 * np.pi * df_featured['week_of_year'] / 52)

    # Seasonal flags
    df_featured['is_weekend'] = df_featured['day_of_week'].isin([5, 6]).astype(int)
    df_featured['is_month_start'] = (df_featured['day'] <= 7).astype(int)
    df_featured['is_month_end'] = (df_featured['day'] >= 24).astype(int)
    df_featured['is_quarter_start'] = df_featured['date'].dt.is_quarter_start.astype(int)
    df_featured['is_quarter_end'] = df_featured['date'].dt.is_quarter_end.astype(int)

    print("   ✅ Created cyclical and seasonal features")
    return df_featured

def create_trend_features(df, columns, windows=[7, 14, 30]):
    """Create trend and momentum features"""
    print("📊 Creating trend and momentum features...")

    df_featured = df.copy()

    for col in columns:
        if col in df.columns:
            for window in windows:
                # Trend (slope) using linear regression on rolling window
                trend_col = f"{col}_trend_{window}d"
                df_featured[trend_col] = df_featured[col].rolling(window=window, min_periods=window).apply(
                    lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 2 else 0,
                    raw=True
                )

                # Momentum (percentage change)
                momentum_col = f"{col}_momentum_{window}d"
                df_featured[momentum_col] = df_featured[col].pct_change(periods=window)

                # Volatility (coefficient of variation)
                volatility_col = f"{col}_volatility_{window}d"
                rolling_mean = df_featured[col].rolling(window=window, min_periods=window)
                rolling_std = df_featured[col].rolling(window=window, min_periods=window)
                df_featured[volatility_col] = (rolling_std.std() / rolling_mean.mean().abs().replace(0, 1))

                print(f"   ✅ Created trend features for {col} (window: {window}d)")

    return df_featured

def create_interaction_features(df):
    """Create interaction features between different variables"""
    print("🔗 Creating interaction features...")

    df_featured = df.copy()

    # Sales and units interaction
    df_featured['sales_per_unit'] = np.where(
        df_featured['units_ordered'] > 0,
        df_featured['sales_amount'] / df_featured['units_ordered'],
        0
    )

    # Refund and sales interaction
    df_featured['refund_impact'] = df_featured['units_refunded'] * df_featured['sales_per_unit']

    # Seasonal sales patterns
    df_featured['weekend_sales_boost'] = df_featured['sales_amount'] * df_featured['is_weekend']
    df_featured['month_end_sales_boost'] = df_featured['sales_amount'] * df_featured['is_month_end']

    # Feedback and refund correlation
    df_featured['feedback_refund_interaction'] = (
        df_featured['negative_feedback_received'] * df_featured['units_refunded']
    )

    print("   ✅ Created interaction features")
    return df_featured

def create_target_features(df):
    """Create target-related features for prediction"""
    print("🎯 Creating target-related features...")

    df_featured = df.copy()

    # Future refund indicators (for prediction)
    df_featured['next_day_refund'] = df_featured['units_refunded'].shift(-1)
    df_featured['next_week_refund'] = df_featured['units_refunded'].rolling(window=7).mean().shift(-7)

    # High-risk indicators
    df_featured['high_refund_risk'] = (
        (df_featured['refund_rate'] > df_featured['refund_rate'].quantile(0.75)) &
        (df_featured['negative_feedback_received'] > 0)
    ).astype(int)

    df_featured['refund_trend_up'] = (
        df_featured['units_refunded'] > df_featured['units_refunded_lag_7d']
    ).astype(int)

    print("   ✅ Created target-related features")
    return df_featured

def validate_feature_engineering(df_original, df_featured):
    """Validate the feature engineering process"""
    print("🔍 Validating feature engineering...")

    validation = {
        'original_features': len(df_original.columns),
        'new_features': len(df_featured.columns),
        'features_added': len(df_featured.columns) - len(df_original.columns),
        'missing_values_new': df_featured.isnull().sum().sum(),
        'infinite_values': df_featured.select_dtypes(include=[np.number]).isin([np.inf, -np.inf]).sum().sum(),
        'feature_types': {
            'numeric': len(df_featured.select_dtypes(include=[np.number]).columns),
            'categorical': len(df_featured.select_dtypes(include=['object']).columns),
            'datetime': len(df_featured.select_dtypes(include=['datetime']).columns)
        }
    }

    print(f"   📊 Original features: {validation['original_features']}")
    print(f"   📊 New features: {validation['new_features']}")
    print(f"   ➕ Features added: {validation['features_added']}")
    print(f"   🔍 Missing values: {validation['missing_values_new']}")
    print(f"   ⚠️  Infinite values: {validation['infinite_values']}")

    return validation

def create_feature_importance_summary(df_featured):
    """Create a summary of engineered features"""
    print("📋 Creating feature importance summary...")

    feature_summary = {
        'lag_features': [col for col in df_featured.columns if '_lag_' in col],
        'rolling_features': [col for col in df_featured.columns if '_roll_' in col],
        'trend_features': [col for col in df_featured.columns if '_trend_' in col or '_momentum_' in col],
        'seasonal_features': [col for col in df_featured.columns if '_sin' in col or '_cos' in col or 'is_' in col],
        'business_features': [col for col in df_featured.columns if any(keyword in col.lower() for keyword in
                           ['ratio', 'avg', 'per_unit', 'boost', 'interaction', 'impact'])],
        'target_features': [col for col in df_featured.columns if any(keyword in col.lower() for keyword in
                         ['next_', 'high_risk', 'trend_up'])]
    }

    # Count features in each category
    feature_counts = {k: len(v) for k, v in feature_summary.items()}

    print("   📊 Feature categories:")
    for category, count in feature_counts.items():
        print(f"      • {category}: {count} features")

    return feature_summary

def main():
    """Main function to run feature engineering pipeline"""
    print("🔧 Starting Feature Engineering Pipeline for Experiment 2")
    print("=" * 70)

    # File paths
    input_file = "data/cleaned_business_report.csv"
    output_file = "data/feature_engineered_business_report.csv"
    feature_summary_file = "reports/feature_engineering_summary.json"
    validation_file = "reports/feature_validation_report.json"

    # Load cleaned data
    df = load_cleaned_data(input_file)
    original_df = df.copy()

    # Define columns for feature engineering
    lag_columns = ['sales_amount', 'units_ordered', 'units_refunded', 'refund_rate',
                   'feedback_received', 'negative_feedback_received']

    rolling_columns = ['sales_amount', 'units_ordered', 'units_refunded', 'refund_rate']

    trend_columns = ['sales_amount', 'units_ordered', 'units_refunded']

    # Step 1: Create lag features
    df = create_lag_features(df, lag_columns)

    # Step 2: Create rolling features
    df = create_rolling_features(df, rolling_columns)

    # Step 3: Create business features
    df = create_business_features(df)

    # Step 4: Create seasonal features
    df = create_seasonal_features(df)

    # Step 5: Create trend features
    df = create_trend_features(df, trend_columns)

    # Step 6: Create interaction features
    df = create_interaction_features(df)

    # Step 7: Create target features
    df = create_target_features(df)

    # Step 8: Validate feature engineering
    validation_report = validate_feature_engineering(original_df, df)

    # Step 9: Create feature summary
    feature_summary = create_feature_importance_summary(df)

    # Save feature engineered data
    df.to_csv(output_file, index=False)
    print(f"✅ Feature engineered data saved to: {output_file}")

    # Save feature summary
    with open(feature_summary_file, 'w') as f:
        json.dump(feature_summary, f, indent=2)
    print(f"✅ Feature engineering summary saved to: {feature_summary_file}")

    # Save validation report
    with open(validation_file, 'w') as f:
        json.dump(validation_report, f, indent=2, default=str)
    print(f"✅ Feature validation report saved to: {validation_file}")

    print("\n" + "=" * 70)
    print("🎯 Feature Engineering Summary:")
    print(f"   📊 Original features: {validation_report['original_features']}")
    print(f"   📊 Final features: {validation_report['new_features']}")
    print(f"   ➕ Features added: {validation_report['features_added']}")
    print(f"   🔍 Missing values: {validation_report['missing_values_new']}")
    print("=" * 70)

    print("\n✅ Feature engineering completed successfully!")
    print("📁 Generated files:")
    print(f"   • Feature Engineered Dataset: {output_file}")
    print(f"   • Feature Summary: {feature_summary_file}")
    print(f"   • Validation Report: {validation_file}")

if __name__ == "__main__":
    main()
