import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path('data/')

train_log = pd.read_csv(DATA_PATH / 'train_log.csv')
test_log = pd.read_csv(DATA_PATH / 'test_log.csv')

def load_lightcurve(object_id, metadata_df, data_path):
    split = metadata_df[metadata_df['object_id'] == object_id]['split'].values[0]
    
    if object_id in train_log['object_id'].values:
        file_path = data_path / split / 'train_full_lightcurves.csv'
    else:
        file_path = data_path / split / 'test_full_lightcurves.csv'
    
    lc = pd.read_csv(file_path)
    lc = lc[lc['object_id'] == object_id].copy()
    
    return lc

def extract_features(object_id, metadata_df, data_path):
    features = {}
    
    meta = metadata_df[metadata_df['object_id'] == object_id].iloc[0]
    
    features['redshift'] = meta['Z']
    features['ebv'] = meta['EBV']
    
    if 'Z_err' in meta and not pd.isna(meta['Z_err']):
        features['z_err'] = meta['Z_err']
    else:
        features['z_err'] = 0
    
    try:
        lc = load_lightcurve(object_id, metadata_df, data_path)
    except:
        return {**features, **{f'error_loading': 1}}
    
    features['error_loading'] = 0
    
    filters = ['u', 'g', 'r', 'i', 'z', 'y']
    
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) == 0:
            features[f'{filt}_detected'] = 0
            features[f'{filt}_n_obs'] = 0
            continue
        
        features[f'{filt}_detected'] = 1
        
        flux = filt_data['Flux'].values
        flux_err = filt_data['Flux_err'].values
        time = filt_data['Time (MJD)'].values
        
        sort_idx = np.argsort(time)
        flux = flux[sort_idx]
        flux_err = flux_err[sort_idx]
        time = time[sort_idx]
        
        features[f'{filt}_mean'] = np.mean(flux)
        features[f'{filt}_std'] = np.std(flux)
        features[f'{filt}_max'] = np.max(flux)
        features[f'{filt}_min'] = np.min(flux)
        features[f'{filt}_median'] = np.median(flux)
        
        if len(flux) > 2:
            features[f'{filt}_skew'] = pd.Series(flux).skew()
            features[f'{filt}_kurtosis'] = pd.Series(flux).kurtosis()
        else:
            features[f'{filt}_skew'] = 0
            features[f'{filt}_kurtosis'] = 0
        
        peak_idx = np.argmax(flux)
        features[f'{filt}_peak_flux'] = flux[peak_idx]
        features[f'{filt}_peak_time'] = time[peak_idx]
        
        features[f'{filt}_rise_time'] = time[peak_idx] - time[0] if peak_idx > 0 else 0
        features[f'{filt}_decline_time'] = time[-1] - time[peak_idx] if peak_idx < len(time) - 1 else 0
        
        if features[f'{filt}_decline_time'] > 0:
            features[f'{filt}_rise_decline_ratio'] = features[f'{filt}_rise_time'] / features[f'{filt}_decline_time']
        else:
            features[f'{filt}_rise_decline_ratio'] = 0
        
        features[f'{filt}_amplitude'] = np.max(flux) - np.min(flux)
        features[f'{filt}_duration'] = time[-1] - time[0]
        features[f'{filt}_n_obs'] = len(flux)
        
        if len(time) > 1:
            time_diffs = np.diff(time)
            features[f'{filt}_median_cadence'] = np.median(time_diffs)
            features[f'{filt}_cadence_std'] = np.std(time_diffs)
        else:
            features[f'{filt}_median_cadence'] = 0
            features[f'{filt}_cadence_std'] = 0
        
        snr = flux / (flux_err + 1e-10)
        features[f'{filt}_mean_snr'] = np.mean(snr)
        features[f'{filt}_max_snr'] = np.max(snr)
        
        features[f'{filt}_negative_flux_ratio'] = np.sum(flux < 0) / len(flux)
        features[f'{filt}_mad'] = np.median(np.abs(flux - np.median(flux)))
    
    if features.get('g_detected', 0) and features.get('r_detected', 0):
        features['g_minus_r_peak'] = features['g_peak_flux'] - features['r_peak_flux']
        features['g_minus_r_mean'] = features['g_mean'] - features['r_mean']
    else:
        features['g_minus_r_peak'] = 0
        features['g_minus_r_mean'] = 0
    
    if features.get('u_detected', 0) and features.get('g_detected', 0):
        features['u_minus_g_peak'] = features['u_peak_flux'] - features['g_peak_flux']
    else:
        features['u_minus_g_peak'] = 0
    
    features['total_observations'] = len(lc)
    features['total_duration'] = lc['Time (MJD)'].max() - lc['Time (MJD)'].min()
    features['n_filters_detected'] = sum([features.get(f'{f}_detected', 0) for f in filters])
    
    return features

train_features = []
for idx, row in tqdm(train_log.iterrows(), total=len(train_log)):
    object_id = row['object_id']
    features = extract_features(object_id, train_log, DATA_PATH)
    features['object_id'] = object_id
    features['target'] = row['target']
    train_features.append(features)

train_features_df = pd.DataFrame(train_features)
train_features_df.to_csv('train_features.csv', index=False)

test_features = []
for idx, row in tqdm(test_log.iterrows(), total=len(test_log)):
    object_id = row['object_id']
    features = extract_features(object_id, test_log, DATA_PATH)
    features['object_id'] = object_id
    test_features.append(features)

test_features_df = pd.DataFrame(test_features)
test_features_df.to_csv('test_features.csv', index=False)

numeric_features = train_features_df.select_dtypes(include=[np.number]).columns
numeric_features = [f for f in numeric_features if f not in ['object_id', 'target']]

correlations = train_features_df[numeric_features + ['target']].corr()['target'].abs().sort_values(ascending=False)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

top_features = correlations.head(11).index[1:11]
train_features_df.boxplot(column=list(top_features[:5]), by='target', ax=axes[0, 0])
axes[0, 0].set_title('Top 5 Correlated Features by Target')
axes[0, 0].set_xlabel('Target')

for i, feat in enumerate(top_features[:4]):
    if i < 4:
        row = i // 2
        col = 1 if i % 2 else 0
        if i > 0:
            train_features_df[train_features_df['target']==0][feat].hist(bins=30, alpha=0.5, label='Non-TDE', ax=axes[row, col])
            train_features_df[train_features_df['target']==1][feat].hist(bins=30, alpha=0.5, label='TDE', ax=axes[row, col])
            axes[row, col].set_title(f'{feat}')
            axes[row, col].legend()

plt.tight_layout()
plt.savefig('step2_feature_analysis.png', dpi=150, bbox_inches='tight')