import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

train_df = pd.read_csv('train_features_advanced.csv')
test_df = pd.read_csv('test_features_advanced.csv')

X = train_df.drop(['object_id', 'target'], axis=1)
y = train_df['target']
X_test = test_df.drop(['object_id'], axis=1)
test_ids = test_df['object_id']

X = X.fillna(X.median())
X_test = X_test.fillna(X.median())
X_test = X_test[X.columns]

pos_weight = (len(y) - y.sum()) / y.sum()

lgb_params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.02,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'scale_pos_weight': pos_weight,
    'max_depth': 7,
    'min_child_samples': 20,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1
}

xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 6,
    'learning_rate': 0.02,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'scale_pos_weight': pos_weight,
    'min_child_weight': 5,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'tree_method': 'hist',
    'verbosity': 0
}

cat_params = {
    'loss_function': 'Logloss',
    'eval_metric': 'F1',
    'learning_rate': 0.02,
    'depth': 6,
    'l2_leaf_reg': 3,
    'auto_class_weights': 'Balanced',
    'verbose': False,
    'random_seed': 42
}

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
oof_cat = np.zeros(len(X))

test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))
test_cat = np.zeros(len(X_test))

models_lgb = []
models_xgb = []
models_cat = []

fold_scores = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model_lgb = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=2000,
        valid_sets=[val_data],
        callbacks=[
            lgb.early_stopping(stopping_rounds=100),
            lgb.log_evaluation(period=0)
        ]
    )
    
    oof_lgb[val_idx] = model_lgb.predict(X_val)
    test_lgb += model_lgb.predict(X_test) / n_folds
    models_lgb.append(model_lgb)
    
    model_xgb = xgb.XGBClassifier(
        **xgb_params,
        n_estimators=2000,
        early_stopping_rounds=100
    )
    
    model_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    oof_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    test_xgb += model_xgb.predict_proba(X_test)[:, 1] / n_folds
    models_xgb.append(model_xgb)
    
    model_cat = CatBoostClassifier(
        **cat_params,
        iterations=2000,
        early_stopping_rounds=100
    )
    
    model_cat.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        verbose=False
    )
    
    oof_cat[val_idx] = model_cat.predict_proba(X_val)[:, 1]
    test_cat += model_cat.predict_proba(X_test)[:, 1] / n_folds
    models_cat.append(model_cat)
    
    oof_ensemble = (oof_lgb[val_idx] + oof_xgb[val_idx] + oof_cat[val_idx]) / 3
    
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores_lgb = [f1_score(y_val, oof_lgb[val_idx] >= t) for t in thresholds]
    f1_scores_xgb = [f1_score(y_val, oof_xgb[val_idx] >= t) for t in thresholds]
    f1_scores_cat = [f1_score(y_val, oof_cat[val_idx] >= t) for t in thresholds]
    f1_scores_ens = [f1_score(y_val, oof_ensemble >= t) for t in thresholds]
    
    best_thresh_ens = thresholds[np.argmax(f1_scores_ens)]
    
    f1_lgb = max(f1_scores_lgb)
    f1_xgb = max(f1_scores_xgb)
    f1_cat = max(f1_scores_cat)
    f1_ens = max(f1_scores_ens)
    
    fold_scores.append({
        'fold': fold + 1,
        'lgb_f1': f1_lgb,
        'xgb_f1': f1_xgb,
        'cat_f1': f1_cat,
        'ensemble_f1': f1_ens,
        'threshold': best_thresh_ens
    })

fold_scores_df = pd.DataFrame(fold_scores)

def weighted_f1(weights, preds_list, y_true):
    weights = np.abs(weights)
    weights = weights / weights.sum()
    
    ensemble = sum(w * p for w, p in zip(weights, preds_list))
    
    thresholds = np.arange(0.1, 0.9, 0.02)
    f1_scores = [f1_score(y_true, ensemble >= t) for t in thresholds]
    return -max(f1_scores)

initial_weights = [1/3, 1/3, 1/3]
result = minimize(
    weighted_f1,
    initial_weights,
    args=([oof_lgb, oof_xgb, oof_cat], y),
    method='Nelder-Mead'
)

optimal_weights = np.abs(result.x)
optimal_weights = optimal_weights / optimal_weights.sum()

oof_weighted = (optimal_weights[0] * oof_lgb + 
                optimal_weights[1] * oof_xgb + 
                optimal_weights[2] * oof_cat)

thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = [f1_score(y, oof_weighted >= t) for t in thresholds]
best_threshold_weighted = thresholds[np.argmax(f1_scores)]
best_f1_weighted = max(f1_scores)

oof_simple = (oof_lgb + oof_xgb + oof_cat) / 3
f1_scores_simple = [f1_score(y, oof_simple >= t) for t in thresholds]
best_threshold_simple = thresholds[np.argmax(f1_scores_simple)]
best_f1_simple = max(f1_scores_simple)

if best_f1_weighted > best_f1_simple:
    final_oof = oof_weighted
    final_test = (optimal_weights[0] * test_lgb + 
                  optimal_weights[1] * test_xgb + 
                  optimal_weights[2] * test_cat)
    best_threshold = best_threshold_weighted
    best_f1 = best_f1_weighted
else:
    final_oof = oof_simple
    final_test = (test_lgb + test_xgb + test_cat) / 3
    best_threshold = best_threshold_simple
    best_f1 = best_f1_simple

meta_train = np.column_stack([oof_lgb, oof_xgb, oof_cat])
meta_test = np.column_stack([test_lgb, test_xgb, test_cat])

meta_model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)
meta_model.fit(meta_train, y)

oof_stacking = meta_model.predict_proba(meta_train)[:, 1]
test_stacking = meta_model.predict_proba(meta_test)[:, 1]

f1_scores_stack = [f1_score(y, oof_stacking >= t) for t in thresholds]
best_threshold_stack = thresholds[np.argmax(f1_scores_stack)]
best_f1_stack = max(f1_scores_stack)

best_method_f1 = max(best_f1_simple, best_f1_weighted, best_f1_stack)
if best_f1_stack == best_method_f1:
    final_test = test_stacking
    best_threshold = best_threshold_stack
    best_f1 = best_f1_stack
elif best_f1_weighted == best_method_f1:
    pass
else:
    pass

final_predictions = (final_test >= best_threshold).astype(int)
submission = pd.DataFrame({
    'object_id': test_ids,
    'prediction': final_predictions
})
submission.to_csv('submission_ensemble_best.csv', index=False)

strategies = [
    ('simple_avg', (test_lgb + test_xgb + test_cat) / 3, best_threshold_simple),
    ('weighted', optimal_weights[0] * test_lgb + optimal_weights[1] * test_xgb + optimal_weights[2] * test_cat, best_threshold_weighted),
    ('stacking', test_stacking, best_threshold_stack),
]

for name, preds, thresh in strategies:
    final_preds = (preds >= thresh).astype(int)
    sub = pd.DataFrame({
        'object_id': test_ids,
        'prediction': final_preds
    })
    filename = f'submission_{name}.csv'
    sub.to_csv(filename, index=False)

for offset in [-0.1, -0.05, 0, 0.05, 0.1]:
    thresh = best_threshold + offset
    if 0.1 <= thresh <= 0.9:
        preds = (final_test >= thresh).astype(int)
        sub = pd.DataFrame({
            'object_id': test_ids,
            'prediction': preds
        })
        filename = f'submission_best_thresh_{thresh:.3f}.csv'
        sub.to_csv(filename, index=False)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

methods = ['LGB', 'XGB', 'CAT', 'Simple\nAvg', 'Weighted', 'Stacking']
scores = [
    fold_scores_df['lgb_f1'].mean(),
    fold_scores_df['xgb_f1'].mean(),
    fold_scores_df['cat_f1'].mean(),
    best_f1_simple,
    best_f1_weighted,
    best_f1_stack
]
colors = ['blue', 'orange', 'purple', 'green', 'red', 'brown']
axes[0, 0].bar(methods, scores, color=colors)
axes[0, 0].set_title('Model Performance Comparison', fontweight='bold')
axes[0, 0].set_ylabel('F1 Score')
axes[0, 0].set_ylim([min(scores) - 0.05, max(scores) + 0.05])
for i, (m, s) in enumerate(zip(methods, scores)):
    axes[0, 0].text(i, s, f'{s:.4f}', ha='center', va='bottom')

axes[0, 1].plot(thresholds, [f1_score(y, final_oof >= t) for t in thresholds], 'b-', linewidth=2)
axes[0, 1].axvline(best_threshold, color='r', linestyle='--', label=f'Best: {best_threshold:.3f}')
axes[0, 1].set_xlabel('Threshold')
axes[0, 1].set_ylabel('F1 Score')
axes[0, 1].set_title('F1 Score vs Threshold (Best Ensemble)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[0, 2].hist(final_oof[y==0], bins=50, alpha=0.5, label='Non-TDE', density=True)
axes[0, 2].hist(final_oof[y==1], bins=50, alpha=0.5, label='TDE', density=True)
axes[0, 2].axvline(best_threshold, color='r', linestyle='--', label='Threshold')
axes[0, 2].set_xlabel('Predicted Probability')
axes[0, 2].set_ylabel('Density')
axes[0, 2].set_title('Best Ensemble Prediction Distribution')
axes[0, 2].legend()

fold_scores_df[['lgb_f1', 'xgb_f1', 'cat_f1', 'ensemble_f1']].plot(kind='line', ax=axes[1, 0], marker='o')
axes[1, 0].set_xlabel('Fold')
axes[1, 0].set_ylabel('F1 Score')
axes[1, 0].set_title('Performance Across Folds')
axes[1, 0].legend(['LightGBM', 'XGBoost', 'CatBoost', 'Ensemble'])
axes[1, 0].grid(True, alpha=0.3)

if best_f1_weighted >= best_f1_simple:
    axes[1, 1].pie(optimal_weights, labels=['LightGBM', 'XGBoost', 'CatBoost'], 
                   autopct='%1.1f%%', startangle=90)
    axes[1, 1].set_title('Optimal Ensemble Weights')
else:
    axes[1, 1].pie([1/3, 1/3, 1/3], labels=['LightGBM', 'XGBoost', 'CatBoost'], 
                   autopct='%1.1f%%', startangle=90)
    axes[1, 1].set_title('Simple Average Weights')

corr_data = pd.DataFrame({
    'LGB': oof_lgb,
    'XGB': oof_xgb,
    'CAT': oof_cat
})
sns.heatmap(corr_data.corr(), annot=True, cmap='coolwarm', ax=axes[1, 2], vmin=0.8, vmax=1)
axes[1, 2].set_title('Model Prediction Correlation')

plt.tight_layout()
plt.savefig('step4_ensemble_analysis.png', dpi=150, bbox_inches='tight')

with open('models_ensemble.pkl', 'wb') as f:
    pickle.dump({
        'lgb': models_lgb,
        'xgb': models_xgb,
        'cat': models_cat,
        'meta': meta_model,
        'weights': optimal_weights,
        'threshold': best_threshold
    }, f)

np.save('oof_predictions_ensemble.npy', final_oof)
np.save('test_predictions_ensemble.npy', final_test)