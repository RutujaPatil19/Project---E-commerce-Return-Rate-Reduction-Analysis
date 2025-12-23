"""
E-Commerce Return Rate Prediction Model
Production-ready Python implementation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, auc, precision_recall_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. DATA LOADING & CLEANING
# ==========================================

def load_and_clean_data(order_file, return_file):
    """Load and merge order and return datasets"""
    orders = pd.read_csv(order_file)
    returns = pd.read_csv(return_file)
    
    # Merge datasets
    data = orders.merge(
        returns[['order_id', 'return_status']], 
        on='order_id', 
        how='left'
    )
    
    # Fill return_status NaN with 0 (no return)
    data['is_returned'] = data['return_status'].notna().astype(int)
    
    # Handle missing values
    data = data.fillna({
        'customer_reviews': data['customer_reviews'].median(),
        'days_since_signup': data['days_since_signup'].median()
    })
    
    # Remove duplicates
    data = data.drop_duplicates(subset=['order_id'], keep='first')
    
    # Outlier treatment (IQR method) for price
    Q1 = data['price'].quantile(0.25)
    Q3 = data['price'].quantile(0.75)
    IQR = Q3 - Q1
    data = data[~((data['price'] < (Q1 - 1.5 * IQR)) | 
                  (data['price'] > (Q3 + 1.5 * IQR)))]
    
    return data

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

def create_features(data):
    """Engineer predictive features"""
    df = data.copy()
    
    # Temporal features
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['month_ordered'] = df['order_date'].dt.month
    df['day_of_week'] = df['order_date'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Product price features
    category_price_mean = df.groupby('product_category')['price'].transform('mean')
    df['price_deviation'] = (df['price'] - category_price_mean) / category_price_mean
    df['price_bin'] = pd.qcut(df['price'], q=5, labels=[1,2,3,4,5], duplicates='drop')
    
    # Supplier quality features
    supplier_return_rate = df.groupby('supplier_id')['is_returned'].transform('mean')
    df['supplier_return_rate'] = supplier_return_rate
    
    # Customer features
    df['repeat_customer'] = (df['customer_lifetime_orders'] > 1).astype(int)
    df['customer_avg_order_value'] = df.groupby('customer_id')['price'].transform('mean')
    
    # Marketing channel features
    channel_return_rate = df.groupby('marketing_channel')['is_returned'].transform('mean')
    df['channel_return_rate'] = channel_return_rate
    
    return df

# ==========================================
# 3. EXPLORATORY DATA ANALYSIS
# ==========================================

def exploratory_analysis(data):
    """Perform EDA and generate insights"""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Return rate by category
    category_returns = data.groupby('product_category')['is_returned'].agg([
        ('total_orders', 'count'),
        ('total_returns', 'sum'),
        ('return_rate_%', lambda x: (x.sum()/len(x))*100)
    ]).sort_values('return_rate_%', ascending=False)
    
    print("\n1. RETURN RATE BY PRODUCT CATEGORY:")
    print(category_returns.round(2))
    
    # Return rate by geography
    geo_returns = data.groupby('geography')['is_returned'].agg([
        ('total_orders', 'count'),
        ('total_returns', 'sum'),
        ('return_rate_%', lambda x: (x.sum()/len(x))*100)
    ]).sort_values('return_rate_%', ascending=False)
    
    print("\n2. RETURN RATE BY GEOGRAPHY:")
    print(geo_returns.round(2))
    
    # Return rate by marketing channel
    channel_returns = data.groupby('marketing_channel')['is_returned'].agg([
        ('total_orders', 'count'),
        ('total_returns', 'sum'),
        ('return_rate_%', lambda x: (x.sum()/len(x))*100)
    ]).sort_values('return_rate_%', ascending=False)
    
    print("\n3. RETURN RATE BY MARKETING CHANNEL:")
    print(channel_returns.round(2))
    
    # Top 10 high-risk suppliers
    supplier_returns = data.groupby('supplier_id')['is_returned'].agg([
        ('total_orders', 'count'),
        ('total_returns', 'sum'),
        ('return_rate_%', lambda x: (x.sum()/len(x))*100)
    ]).sort_values('return_rate_%', ascending=False).head(10)
    
    print("\n4. TOP 10 HIGH-RISK SUPPLIERS:")
    print(supplier_returns.round(2))
    
    # Overall statistics
    print(f"\n5. OVERALL DATASET STATISTICS:")
    print(f"   Total Orders: {len(data):,}")
    print(f"   Total Returns: {data['is_returned'].sum():,}")
    print(f"   Overall Return Rate: {(data['is_returned'].sum()/len(data))*100:.2f}%")

# ==========================================
# 4. MODEL DEVELOPMENT & TRAINING
# ==========================================

def prepare_model_data(data):
    """Prepare features and target for modeling"""
    
    # Select features
    categorical_features = ['product_category', 'marketing_channel', 'geography', 'supplier_id']
    numerical_features = [
        'price', 'customer_reviews', 'product_age_days', 
        'days_since_signup', 'customer_lifetime_orders',
        'price_deviation', 'supplier_return_rate', 'channel_return_rate'
    ]
    
    # Encode categorical variables
    df_encoded = data.copy()
    label_encoders = {}
    
    for col in categorical_features:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        label_encoders[col] = le
    
    # Prepare X and y
    features = categorical_features + numerical_features
    X = df_encoded[features]
    y = df_encoded['is_returned']
    
    return X, y, label_encoders, features

def train_logistic_regression_model(X, y):
    """Train logistic regression model"""
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train logistic regression with class weights
    model = LogisticRegression(
        C=1.0,
        class_weight='balanced',
        max_iter=1000,
        random_state=42,
        solver='lbfgs'
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    print("\n" + "="*60)
    print("MODEL EVALUATION METRICS")
    print("="*60)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Return', 'Return']))
    
    # ROC-AUC Score
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:\n{cm}")
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    print(f"\nCross-Validation ROC-AUC (5-Fold): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    return model, scaler, X_test, y_test, y_pred_proba

# ==========================================
# 5. FEATURE IMPORTANCE & PREDICTION
# ==========================================

def get_feature_importance(model, feature_names):
    """Extract and visualize feature importance"""
    
    importance = np.abs(model.coef_[0])
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE (Top 12)")
    print("="*60)
    print(importance_df.head(12).to_string(index=False))
    
    return importance_df

def predict_return_risk(model, scaler, X_data, feature_names):
    """Predict return probability and risk score"""
    
    X_scaled = scaler.transform(X_data)
    return_probability = model.predict_proba(X_scaled)[:, 1]
    
    # Convert to risk score (1-100)
    risk_score = (return_probability * 100).round(2)
    
    return risk_score

def export_high_risk_products(data, risk_scores, threshold=75):
    """Export high-risk products to CSV"""
    
    high_risk = data.copy()
    high_risk['return_risk_score'] = risk_scores
    high_risk = high_risk[high_risk['return_risk_score'] >= threshold].sort_values(
        'return_risk_score', ascending=False
    )
    
    output_cols = [
        'order_id', 'product_id', 'product_name', 'product_category',
        'price', 'supplier_id', 'marketing_channel', 'return_risk_score'
    ]
    
    high_risk[output_cols].to_csv('high_risk_products.csv', index=False)
    print(f"\nExported {len(high_risk)} high-risk products to 'high_risk_products.csv'")
    
    return high_risk

# ==========================================
# 6. MODEL SERIALIZATION
# ==========================================

def save_model_artifacts(model, scaler, label_encoders, features):
    """Save trained model and preprocessing objects"""
    
    artifacts = {
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_names': features
    }
    
    with open('return_prediction_model.pkl', 'wb') as f:
        pickle.dump(artifacts, f)
    
    print("\nModel artifacts saved to 'return_prediction_model.pkl'")

def load_model_artifacts():
    """Load trained model and preprocessing objects"""
    
    with open('return_prediction_model.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    
    return artifacts

# ==========================================
# 7. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("E-COMMERCE RETURN RATE PREDICTION MODEL")
    print("="*60)
    
    # Load and clean data
    print("\n[1/5] Loading and cleaning data...")
    data = load_and_clean_data('orders.csv', 'returns.csv')
    
    # Feature engineering
    print("[2/5] Creating features...")
    data = create_features(data)
    
    # EDA
    print("[3/5] Performing exploratory analysis...")
    exploratory_analysis(data)
    
    # Model preparation and training
    print("\n[4/5] Training logistic regression model...")
    X, y, label_encoders, features = prepare_model_data(data)
    model, scaler, X_test, y_test, y_pred_proba = train_logistic_regression_model(X, y)
    
    # Feature importance
    print("\n[5/5] Extracting insights and generating outputs...")
    importance_df = get_feature_importance(model, features)
    
    # Predict risk scores
    risk_scores = predict_return_risk(model, scaler, X, features)
    data['return_risk_score'] = risk_scores
    
    # Export high-risk products
    high_risk_df = export_high_risk_products(data, risk_scores, threshold=75)
    
    # Save model
    save_model_artifacts(model, scaler, label_encoders, features)
    
    print("\n" + "="*60)
    print("PROJECT COMPLETION SUMMARY")
    print("="*60)
    print(f"✓ Dataset: {len(data):,} orders processed")
    print(f"✓ Features: {len(features)} predictive variables")
    print(f"✓ Model Accuracy: ROC-AUC {roc_auc_score(y_test, y_pred_proba):.4f}")
    print(f"✓ High-Risk Products: {len(high_risk_df)} SKUs identified")
    print(f"✓ Deliverables: Model, scaler, and high-risk products CSV")
    print("="*60 + "\n")
