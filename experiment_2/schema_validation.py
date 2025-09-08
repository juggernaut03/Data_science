#!/usr/bin/env python3
"""
Schema Validation Script for Business Report Dataset
Experiment 2: Data Profiling, Cleaning & Feature Engineering

This script performs comprehensive schema validation using pandas and custom validation functions
(simplified alternative to Great Expectations):
- Data type validation
- Range and constraint validation
- Statistical distribution checks
- Missing value validation
- Business rule validation
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

def load_feature_engineered_data(filepath):
    """Load the feature engineered dataset"""
    print("📂 Loading feature engineered data...")
    df = pd.read_csv(filepath, parse_dates=['date'])
    print(f"✅ Loaded {len(df)} records with {len(df.columns)} columns")
    return df

def validate_data_types(df):
    """Validate data types for each column"""
    print("🔢 Validating data types...")

    type_validation = {}

    # Expected data types
    expected_types = {
        'date': 'datetime64[ns]',
        'sales_amount': 'float64',
        'sales_amount_b2b': 'float64',
        'units_ordered': 'int64',
        'units_ordered_b2b': 'int64',
        'total_order_items': 'int64',
        'total_order_items_b2b': 'int64',
        'units_refunded': 'int64',
        'refund_rate': 'float64',
        'feedback_received': 'int64',
        'negative_feedback_received': 'int64',
        'negative_feedback_rate': 'float64',
        'year': 'int64',
        'month': 'int64',
        'day': 'int64',
        'day_of_week': 'int64',
        'day_of_year': 'int64',
        'week_of_year': 'int64',
        'quarter': 'int64'
    }

    for col, expected_type in expected_types.items():
        if col in df.columns:
            actual_type = str(df[col].dtype)
            is_valid = actual_type == expected_type
            type_validation[col] = {
                'expected': expected_type,
                'actual': actual_type,
                'valid': is_valid
            }

    return type_validation

def validate_ranges(df):
    """Validate value ranges for columns"""
    print("📏 Validating value ranges...")

    range_validation = {}

    # Date range validation
    if 'date' in df.columns:
        date_min = df['date'].min()
        date_max = df['date'].max()
        range_validation['date'] = {
            'min': str(date_min),
            'max': str(date_max),
            'expected_min': '2023-01-01',
            'expected_max': '2026-12-31',
            'valid': date_min >= pd.Timestamp('2023-01-01') and date_max <= pd.Timestamp('2026-12-31')
        }

    # Numeric range validations
    range_checks = {
        'sales_amount': {'min': 0, 'max': None},
        'sales_amount_b2b': {'min': 0, 'max': None},
        'units_ordered': {'min': 0, 'max': None},
        'units_ordered_b2b': {'min': 0, 'max': None},
        'total_order_items': {'min': 0, 'max': None},
        'total_order_items_b2b': {'min': 0, 'max': None},
        'units_refunded': {'min': 0, 'max': None},
        'refund_rate': {'min': 0, 'max': 1},
        'negative_feedback_rate': {'min': 0, 'max': 1},
        'year': {'min': 2023, 'max': 2026},
        'month': {'min': 1, 'max': 12},
        'day': {'min': 1, 'max': 31},
        'day_of_week': {'min': 0, 'max': 6}
    }

    for col, limits in range_checks.items():
        if col in df.columns:
            col_min = df[col].min()
            col_max = df[col].max()
            valid_min = limits['min'] is None or col_min >= limits['min']
            valid_max = limits['max'] is None or col_max <= limits['max']

            range_validation[col] = {
                'actual_min': float(col_min) if pd.notnull(col_min) else None,
                'actual_max': float(col_max) if pd.notnull(col_max) else None,
                'expected_min': limits['min'],
                'expected_max': limits['max'],
                'valid': valid_min and valid_max
            }

    return range_validation

def validate_missing_values(df):
    """Validate missing values in the dataset"""
    print("🔍 Validating missing values...")

    missing_validation = {}

    # Core columns should have no missing values
    core_columns = ['date', 'sales_amount', 'units_ordered', 'units_refunded']

    for col in core_columns:
        if col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            missing_validation[col] = {
                'missing_count': int(missing_count),
                'missing_percentage': float(missing_pct),
                'valid': missing_count == 0
            }

    # Engineered features may have missing values (acceptable)
    engineered_features = [col for col in df.columns if '_lag_' in col or '_roll_' in col]

    for col in engineered_features[:10]:  # Check first 10 engineered features
        if col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            # Allow up to 20% missing values for lag/rolling features
            valid = missing_pct <= 20.0
            missing_validation[col] = {
                'missing_count': int(missing_count),
                'missing_percentage': float(missing_pct),
                'valid': valid
            }

    return missing_validation

def validate_business_rules(df):
    """Validate business rules"""
    print("💼 Validating business rules...")

    business_validation = {}

    # Rule 1: Total order items should be >= units ordered
    if 'total_order_items' in df.columns and 'units_ordered' in df.columns:
        violations = (df['total_order_items'] < df['units_ordered']).sum()
        business_validation['order_items_vs_units'] = {
            'violations': int(violations),
            'violation_percentage': float((violations / len(df)) * 100),
            'valid': violations == 0
        }

    # Rule 2: Sales amount should be reasonable (not negative)
    if 'sales_amount' in df.columns:
        negative_sales = (df['sales_amount'] < 0).sum()
        business_validation['non_negative_sales'] = {
            'violations': int(negative_sales),
            'violation_percentage': float((negative_sales / len(df)) * 100),
            'valid': negative_sales == 0
        }

    # Rule 3: Negative feedback should not exceed total feedback
    if 'negative_feedback_received' in df.columns and 'feedback_received' in df.columns:
        violations = (df['negative_feedback_received'] > df['feedback_received']).sum()
        business_validation['feedback_consistency'] = {
            'violations': int(violations),
            'violation_percentage': float((violations / len(df)) * 100),
            'valid': violations == 0
        }

    # Rule 4: B2B sales should not exceed total sales
    if 'sales_amount_b2b' in df.columns and 'sales_amount' in df.columns:
        violations = (df['sales_amount_b2b'] > df['sales_amount']).sum()
        business_validation['b2b_vs_total_sales'] = {
            'violations': int(violations),
            'violation_percentage': float((violations / len(df)) * 100),
            'valid': violations == 0
        }

    return business_validation

def validate_statistics(df):
    """Validate statistical distributions"""
    print("📊 Validating statistical distributions...")

    stats_validation = {}

    # Sales amount distribution
    if 'sales_amount' in df.columns:
        sales_median = df['sales_amount'].median()
        sales_mean = df['sales_amount'].mean()
        sales_std = df['sales_amount'].std()

        stats_validation['sales_amount'] = {
            'mean': float(sales_mean),
            'median': float(sales_median),
            'std': float(sales_std),
            'cv': float(sales_std / sales_mean) if sales_mean != 0 else 0,  # Coefficient of variation
            'skewness': float(df['sales_amount'].skew()),
            'kurtosis': float(df['sales_amount'].kurtosis())
        }

    # Units ordered distribution
    if 'units_ordered' in df.columns:
        units_median = df['units_ordered'].median()
        units_mean = df['units_ordered'].mean()

        stats_validation['units_ordered'] = {
            'mean': float(units_mean),
            'median': float(units_median),
            'valid': abs(units_mean - units_median) < units_mean * 0.5  # Mean and median shouldn't differ too much
        }

    # Refund rate distribution
    if 'refund_rate' in df.columns:
        refund_median = df['refund_rate'].median()
        refund_95th = df['refund_rate'].quantile(0.95)

        stats_validation['refund_rate'] = {
            'median': float(refund_median),
            'p95': float(refund_95th),
            'valid': refund_median <= 0.5 and refund_95th <= 1.0  # Reasonable refund rates
        }

    return stats_validation

def create_validation_report(df, type_validation, range_validation, missing_validation,
                           business_validation, stats_validation):
    """Create comprehensive validation report"""
    print("📋 Creating validation report...")

    # Calculate overall validation results
    total_validations = 0
    passed_validations = 0

    # Count type validations
    for result in type_validation.values():
        total_validations += 1
        if result['valid']:
            passed_validations += 1

    # Count range validations
    for result in range_validation.values():
        total_validations += 1
        if result['valid']:
            passed_validations += 1

    # Count missing value validations
    for result in missing_validation.values():
        total_validations += 1
        if result['valid']:
            passed_validations += 1

    # Count business rule validations
    for result in business_validation.values():
        total_validations += 1
        if result['valid']:
            passed_validations += 1

    report = {
        'validation_timestamp': datetime.now().isoformat(),
        'dataset_info': {
            'rows': len(df),
            'columns': len(df.columns),
            'date_range': {
                'start': str(df['date'].min()) if 'date' in df.columns else None,
                'end': str(df['date'].max()) if 'date' in df.columns else None
            }
        },
        'overall_results': {
            'total_validations': total_validations,
            'passed_validations': passed_validations,
            'failed_validations': total_validations - passed_validations,
            'success_rate': float(passed_validations / total_validations) if total_validations > 0 else 0
        },
        'data_type_validation': type_validation,
        'range_validation': range_validation,
        'missing_value_validation': missing_validation,
        'business_rule_validation': business_validation,
        'statistical_validation': stats_validation
    }

    return report

def main():
    """Main function to run schema validation"""
    print("🔍 Starting Schema Validation for Experiment 2")
    print("=" * 60)

    # File paths
    input_file = "data/feature_engineered_business_report.csv"
    validation_report_file = "reports/schema_validation_report.json"

    # Load feature engineered data
    df = load_feature_engineered_data(input_file)

    # Run validations
    type_validation = validate_data_types(df)
    range_validation = validate_ranges(df)
    missing_validation = validate_missing_values(df)
    business_validation = validate_business_rules(df)
    stats_validation = validate_statistics(df)

    # Create validation report
    validation_report = create_validation_report(
        df, type_validation, range_validation, missing_validation,
        business_validation, stats_validation
    )

    # Save validation report
    with open(validation_report_file, 'w') as f:
        json.dump(validation_report, f, indent=2, default=str)
    print(f"✅ Validation report saved to: {validation_report_file}")

    print("\n" + "=" * 60)
    print("🎯 Schema Validation Summary:")
    print(f"   📊 Total Validations: {validation_report['overall_results']['total_validations']}")
    print(f"   ✅ Passed: {validation_report['overall_results']['passed_validations']}")
    print(f"   ❌ Failed: {validation_report['overall_results']['failed_validations']}")
    print(".1%")
    print("=" * 60)

    # Show validation results by category
    print("\n📊 Validation Results by Category:")

    # Data types
    type_passed = sum(1 for v in type_validation.values() if v['valid'])
    print(f"   🔢 Data Types: {type_passed}/{len(type_validation)} passed")

    # Ranges
    range_passed = sum(1 for v in range_validation.values() if v['valid'])
    print(f"   📏 Ranges: {range_passed}/{len(range_validation)} passed")

    # Missing values
    missing_passed = sum(1 for v in missing_validation.values() if v['valid'])
    print(f"   🔍 Missing Values: {missing_passed}/{len(missing_validation)} passed")

    # Business rules
    business_passed = sum(1 for v in business_validation.values() if v['valid'])
    print(f"   💼 Business Rules: {business_passed}/{len(business_validation)} passed")

    print("\n✅ Schema validation completed!")
    print("📁 Generated files:")
    print(f"   • Validation Report: {validation_report_file}")

if __name__ == "__main__":
    main()
