import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

train_df = pd.read_csv('train_features.csv')
test_df = pd.read_csv('test_features.csv')

X = train_df.drop(['object_id', 'target'], axis=1)
y = train_df['target']
X_test = test_df.drop(['object_id'], axis=1)
test_ids = test_df['object_id']

X = X.fillna(X.median())
X_test = X_test.fillna(X.median())
X_test = X_test[X.columns]

pos_weight = (y == 0).sum() / (y == 1).sum()

n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

oof_predictions = np.zeros(len(X))
test_predictions = np.zeros(len(X_test))
fold_scores = []
models = []

params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.03,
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

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100)
        ]
    )
    
    val_pred_proba = model.predict(X_val)
    test_pred_proba = model.predict(X_test)
    
    oof_predictions[val_idx] = val_pred_proba
    test_predictions += test_pred_proba / n_folds
    
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores = [f1_score(y_val, val_pred_proba >= t) for t in thresholds]
    best_threshold = thresholds[np.argmax(f1_scores)]
    best_f1 = max(f1_scores)
    
    val_pred = (val_pred_proba >= best_threshold).astype(int)
    
    precision = precision_score(y_val, val_pred)
    recall = recall_score(y_val, val_pred)
    
    fold_scores.append({
        'fold': fold + 1,
        'threshold': best_threshold,
        'f1': best_f1,
        'precision': precision,
        'recall': recall
    })
    
    models.append(model)

fold_scores_df = pd.DataFrame(fold_scores)

thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = [f1_score(y, oof_predictions >= t) for t in thresholds]
global_best_threshold = thresholds[np.argmax(f1_scores)]
global_best_f1 = max(f1_scores)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': np.mean([model.feature_importance() for model in models], axis=0)
}).sort_values('importance', ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

feature_importance.head(20).plot(x='feature', y='importance', kind='barh', ax=axes[0, 0])
axes[0, 0].set_title('Top 20 Feature Importance')
axes[0, 0].invert_yaxis()

axes[0, 1].plot(thresholds, f1_scores, 'b-', linewidth=2)
axes[0, 1].axvline(global_best_threshold, color='r', linestyle='--', label=f'Best: {global_best_threshold:.3f}')
axes[0, 1].set_xlabel('Threshold')
axes[0, 1].set_ylabel('F1 Score')
axes[0, 1].set_title('F1 Score vs Threshold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].hist(oof_predictions[y==0], bins=50, alpha=0.5, label='Non-TDE', density=True)
axes[1, 0].hist(oof_predictions[y==1], bins=50, alpha=0.5, label='TDE', density=True)
axes[1, 0].axvline(global_best_threshold, color='r', linestyle='--', label='Threshold')
axes[1, 0].set_xlabel('Predicted Probability')
axes[1, 0].set_ylabel('Density')
axes[1, 0].set_title('OOF Prediction Distribution')
axes[1, 0].legend()

fold_scores_df.plot(x='fold', y=['f1', 'precision', 'recall'], kind='bar', ax=axes[1, 1])
axes[1, 1].set_title('Performance by Fold')
axes[1, 1].set_xlabel('Fold')
axes[1, 1].set_ylabel('Score')
axes[1, 1].legend()
axes[1, 1].set_ylim([0, 1])

plt.tight_layout()
plt.savefig('step3_model_performance.png', dpi=150, bbox_inches='tight')

final_predictions = (test_predictions >= global_best_threshold).astype(int)

submission = pd.DataFrame({
    'object_id': test_ids,
    'prediction': final_predictions
})

submission.to_csv('submission.csv', index=False)

for offset in [-0.05, 0, 0.05]:
    thresh = global_best_threshold + offset
    if 0.1 <= thresh <= 0.9:
        preds = (test_predictions >= thresh).astype(int)
        sub = pd.DataFrame({
            'object_id': test_ids,
            'prediction': preds
        })
        filename = f'submission_thresh_{thresh:.3f}.csv'
        sub.to_csv(filename, index=False)

with open('models.pkl', 'wb') as f:
    pickle.dump(models, f)

np.save('oof_predictions.npy', oof_predictions)
np.save('test_predictions.npy', test_predictions)