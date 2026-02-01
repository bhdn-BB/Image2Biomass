from copy import deepcopy

import numpy as np


def cross_validate_predict(
        model_cls,
        model_params,
        train_data,
        test_data,
        emb_cols,
        sem_tr,
        sem_te,
        feature_engine,
        cfg,

):
    target_max_arr = np.array([cfg.TARGET_MAX[t] for t in cfg.TARGET_NAMES], dtype=float)
    y_pred_test_accum = np.zeros([len(test_data), len(cfg.TARGET_NAMES)], dtype=float)
    n_splits = int(train_data['fold'].nunique())
    X_train_full = train_data[emb_cols].values.astype(np.float32)
    X_test_raw = test_data[emb_cols].values.astype(np.float32)
    y_train_full = train_data[cfg.TARGET_NAMES].values.astype(np.float32)

    for fold in range(n_splits):
        print(f"Processing Fold {fold}...")
        train_mask = train_data['fold'] != fold
        X_tr = X_train_full[train_mask]
        y_tr = y_train_full[train_mask] / target_max_arr
        sem_tr_fold = sem_tr[train_mask]
        engine = deepcopy(feature_engine)
        engine.fit(X_tr, y=y_tr, X_semantic=sem_tr_fold)
        x_tr_eng = engine.transform(X_tr, X_semantic=sem_tr_fold)
        x_te_eng = engine.transform(X_test_raw, X_semantic=sem_te)
        fold_test_pred = np.zeros([len(test_data), len(cfg.TARGET_NAMES)])
        for k, target_name in enumerate(cfg.TARGET_NAMES):
            if target_name == 'Dry_Clover_g':
                fold_test_pred[:, k] = 0.0
            else:
                model = model_cls(**model_params)
                model.fit(x_tr_eng, y_tr[:, k])
                fold_test_pred[:, k] = model.predict(x_te_eng) * target_max_arr[k]
        y_pred_test_accum += fold_test_pred
    return y_pred_test_accum / n_splits
