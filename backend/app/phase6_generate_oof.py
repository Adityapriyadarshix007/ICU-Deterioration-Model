#!/usr/bin/env python3
"""
Regenerate phase6_oof_train_predictions.csv using the EXACT same
per-fold pipeline as Phase 6's run_combination:
- 5-fold StratifiedKFold (seed 42)
- Imputer fit per fold on training portion
- Masks from raw NaN pattern (kept_mask_cols from config)
- Early stopping on the outer CV val fold itself (same as Phase 6)
- Predict on the outer val fold → OOF
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).parent))

from phase6 import (
    fit_imputer, build_masks, build_model, fit_model_with_early_stopping,
    METADATA_COLS, TARGET_COL, MASK_SUFFIX,
)
from config import TABLE_DIR, MODEL_DIR, RANDOM_STATE, N_FOLDS


def main():
    config = joblib.load(MODEL_DIR / "phase6_final_config.pkl")
    imp = config['imputation']
    mdl = config['model']
    mask_variant = config['mask_variant']
    kept_mask_cols = config.get('kept_mask_cols', [])

    print(f"Config: imp={imp} model={mdl} masks={mask_variant} "
          f"kept_masks={len(kept_mask_cols)}")

    train_df = pd.read_csv(TABLE_DIR / "X_train.csv")
    y_train = train_df[TARGET_COL].values
    stay_ids = train_df['stay_id'].values

    mask_cols_train = [c for c in train_df.columns if c.endswith(MASK_SUFFIX)]
    exclude = set(METADATA_COLS) | {TARGET_COL}
    feature_cols = [c for c in train_df.columns
                    if c not in exclude and c not in mask_cols_train]
    X_raw = train_df[feature_cols].copy()

    print(f"X_train raw: {X_raw.shape}, y: {y_train.shape}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(X_raw), dtype=float)

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_raw, y_train)):
        X_tr_raw = X_raw.iloc[tr_idx].reset_index(drop=True)
        X_val_raw = X_raw.iloc[val_idx].reset_index(drop=True)
        y_tr = y_train[tr_idx]
        y_val = y_train[val_idx]

        transform = fit_imputer(imp, X_tr_raw)
        X_tr = transform(X_tr_raw)
        X_val = transform(X_val_raw)

        if mask_variant == 'with_masks':
            m_tr = build_masks(X_tr_raw, kept_mask_cols)
            m_val = build_masks(X_val_raw, kept_mask_cols)
            X_tr = pd.concat([X_tr, m_tr], axis=1)
            X_val = pd.concat([X_val, m_val], axis=1)

        # EXACTLY like Phase 6: early stopping on X_val itself
        model = build_model(mdl)
        model = fit_model_with_early_stopping(mdl, model, X_tr, y_tr, X_val, y_val)

        probs = model.predict_proba(X_val)[:, 1]
        oof[val_idx] = probs

        fold_auroc = roc_auc_score(y_val, probs)
        fold_auprc = average_precision_score(y_val, probs)
        print(f"Fold {fold_idx+1}: AUROC={fold_auroc:.4f}  AUPRC={fold_auprc:.4f}")

    oof_auroc = roc_auc_score(y_train, oof)
    oof_auprc = average_precision_score(y_train, oof)
    print(f"\nOverall OOF AUROC: {oof_auroc:.4f}")
    print(f"Overall OOF AUPRC: {oof_auprc:.4f}")

    out = pd.DataFrame({
        'stay_id': stay_ids,
        'y_true': y_train,
        'y_prob_oof': oof,
    })
    path = TABLE_DIR / "phase6_oof_train_predictions.csv"
    out.to_csv(path, index=False)
    print(f"\nSaved: {path}")
    print(f"Rows: {len(out)}, cols: {list(out.columns)}")


if __name__ == "__main__":
    main()
