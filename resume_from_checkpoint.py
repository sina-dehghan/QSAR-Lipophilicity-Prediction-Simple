"""
resume_from_checkpoint.py
=========================
Run this INSTEAD of the full pipeline to skip the 4-hour training.
It re-generates features (57 min for Mordred) but skips Optuna by 
reusing the exact params your run already found.

Usage:
    python resume_from_checkpoint.py
"""

import numpy as np
import pandas as pd
import os, joblib, time
import xgboost as xgb
from rdkit import Chem
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Import your functions from the main file
from qsar_lipophilicity_simple import (
    load_lipophilicity_data, validate_dataset,
    generate_combined_descriptors_v2, clean_features, scaffold_split
)

if __name__ == '__main__':          
    
    start_time = time.time()
    save_dir = 'app_assets'
    os.makedirs(save_dir, exist_ok=True)

    # ===== STEP 1: Load data =====
    df = load_lipophilicity_data()
    validate_dataset(df)
    smiles_list = df['Drug'].tolist()
    y = df['Y'].values

    # ===== STEP 2-3: Features (this still takes ~57 min for Mordred) =====
    X_raw, feature_names_raw, mordred_columns = generate_combined_descriptors_v2(smiles_list)
    X_clean, feature_names, var_selector, scaler, corr_drop_cols = clean_features(
        X_raw, feature_names_raw, correlation_threshold=0.95
    )

    # ===== STEP 4: Scaffold split =====
    train_idx, val_idx, test_idx = scaffold_split(smiles_list, y)
    X_train, y_train = X_clean[train_idx], y[train_idx]
    X_val, y_val = X_clean[val_idx], y[val_idx]
    X_test, y_test = X_clean[test_idx], y[test_idx]

    # ===== STEP 5: Train XGBoost with YOUR ALREADY-FOUND Optuna params =====
    # (These are the exact params from your 3-hour run — no need to redo Optuna)
    best_params = {
        'learning_rate': 0.0142,
        'max_depth': 6,
        'min_child_weight': 13,
        'subsample': 0.6907,
        'colsample_bytree': 0.4664,
        'reg_alpha': 0.0158,
        'reg_lambda': 0.0477,
        'gamma': 0.1737,
        'n_estimators': 1000,
        'random_state': 42,
    }

    print("\n" + "=" * 80)
    print("Training XGBoost with saved Optuna params (skipping 3h search)")
    print("=" * 80)

    xgb_model = xgb.XGBRegressor(
        **best_params,
        early_stopping_rounds=50,
        eval_metric='rmse'
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    y_xgb_pred = xgb_model.predict(X_test)
    xgb_r2 = r2_score(y_test, y_xgb_pred)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, y_xgb_pred))
    xgb_mae = mean_absolute_error(y_test, y_xgb_pred)
    print(f"  XGBoost Test R²: {xgb_r2:.4f} | RMSE: {xgb_rmse:.4f} | MAE: {xgb_mae:.4f}")

    # ===== STEP 6: Random Forest =====
    print("\n  Training Random Forest...")
    rf_model = RandomForestRegressor(
        n_estimators=500, max_depth=12, min_samples_split=10,
        min_samples_leaf=4, max_features=0.3, random_state=42, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    y_rf_pred = rf_model.predict(X_test)
    rf_r2 = r2_score(y_test, y_rf_pred)
    print(f"  Random Forest Test R²: {rf_r2:.4f}")

    # ===== STEP 7: Stacking =====
    print("\n  Training Stacking Ensemble...")
    stacking_model = StackingRegressor(
        estimators=[
            ('xgb', xgb.XGBRegressor(**best_params)),
            ('rf', RandomForestRegressor(n_estimators=500, max_depth=12, min_samples_split=10,
                                        min_samples_leaf=4, max_features=0.3, random_state=42, n_jobs=-1)),
            ('ridge', Ridge(alpha=10.0)),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5, n_jobs=-1
    )
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])
    stacking_model.fit(X_train_full, y_train_full)

    y_stack_pred = stacking_model.predict(X_test)
    stack_r2 = r2_score(y_test, y_stack_pred)
    stack_rmse = np.sqrt(mean_squared_error(y_test, y_stack_pred))
    stack_mae = mean_absolute_error(y_test, y_stack_pred)
    print(f"  Stacking Test R²: {stack_r2:.4f} | RMSE: {stack_rmse:.4f} | MAE: {stack_mae:.4f}")

    # ===== CHECKPOINT: Save models BEFORE SHAP =====
    print("\n  Saving models (checkpoint)...")
    joblib.dump(xgb_model, os.path.join(save_dir, 'xgb_model.joblib'))
    joblib.dump(stacking_model, os.path.join(save_dir, 'stacking_model.joblib'))

    pipeline_info = {
        'scaler': scaler,
        'var_selector': var_selector,
        'corr_drop_cols': corr_drop_cols,
        'feature_names': feature_names,
        'mordred_columns': mordred_columns,
        'results': {'test_r2': xgb_r2, 'test_rmse': xgb_rmse, 'test_mae': xgb_mae},
        'best_params': best_params,
    }
    joblib.dump(pipeline_info, os.path.join(save_dir, 'pipeline_info.joblib'))
    print("  ✓ Checkpoint saved")

    # ===== STEP 8: SHAP (with the XGBoost 2.x fix) =====
    print("\n" + "=" * 80)
    print("Computing SHAP Explanations")
    print("=" * 80)

    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    try:
        explainer = shap.TreeExplainer(xgb_model)
    except (ValueError, TypeError) as e:
        print(f"  Fixing SHAP/XGBoost 2.x compatibility...")
        print(f"  (Error was: {e})")
        tmp_path = os.path.join(save_dir, '_temp_xgb.json')
        xgb_model.save_model(tmp_path)
        booster = xgb.Booster()
        booster.load_model(tmp_path)
        os.remove(tmp_path)
        explainer = shap.TreeExplainer(booster)
        print(f"  ✓ Fixed!")

    n_explain = min(200, len(X_test))
    X_explain = X_test[:n_explain]
    shap_values = explainer.shap_values(X_explain)
    print(f"  Computed SHAP values for {n_explain} molecules")

    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_explain, feature_names=feature_names, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    joblib.dump(explainer, os.path.join(save_dir, 'shap_explainer.joblib'))
    print(f"  ✓ SHAP saved")

    # ===== STEP 9: Conformal Prediction =====
    print("\n" + "=" * 80)
    print("Computing Conformal Prediction")
    print("=" * 80)

    from mapie.regression import MapieRegressor

    mapie = MapieRegressor(estimator=xgb_model, cv='prefit', method='plus')
    mapie.fit(X_val, y_val)

    y_pred, y_intervals = mapie.predict(X_test, alpha=[0.1])
    in_interval = ((y_test >= y_intervals[:, 0, 0]) & (y_test <= y_intervals[:, 1, 0]))
    coverage = in_interval.mean()
    avg_width = np.mean(y_intervals[:, 1, 0] - y_intervals[:, 0, 0])
    print(f"  90% coverage: {coverage:.1%} | Avg width: ±{avg_width/2:.3f}")

    cal_preds = xgb_model.predict(X_val)
    cal_residuals = np.abs(y_val - cal_preds)
    conformal_info = {
        'cal_residuals': cal_residuals,
        'coverage': coverage,
        'avg_width': avg_width,
        'quantile_90': np.quantile(cal_residuals, 0.9),
    }
    joblib.dump(conformal_info, os.path.join(save_dir, 'conformal_info.joblib'))
    print(f"  ✓ Conformal prediction saved")

    # ===== FINAL REPORT =====
    print("\n" + "=" * 80)
    print("FINAL RESULTS - V2.0")
    print("=" * 80)

    results_df = pd.DataFrame([
        {'Model': 'Random Forest', 'Test R²': rf_r2},
        {'Model': 'XGBoost (Optuna)', 'Test R²': xgb_r2},
        {'Model': 'Stacking Ensemble', 'Test R²': stack_r2},
    ])
    print("\n", results_df.to_string(index=False))

    print(f"\n  V1.0 (random split):   R² = 0.6876")
    print(f"  V2.0 Stacking (scaffold): R² = {stack_r2:.4f}")

    print(f"\n  Saved to {save_dir}/:")
    for f in sorted(os.listdir(save_dir)):
        size = os.path.getsize(os.path.join(save_dir, f))
        print(f"    {f} ({size/1024:.0f} KB)")

    results_df.to_csv('qsar_results_v2.csv', index=False)

    elapsed = time.time() - start_time
    print(f"\n⏱ Total: {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print("\nNEXT: python app.py")