import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy import stats, signal
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = Path('data/')

train_basic = pd.read_csv('train_features.csv')
test_basic = pd.read_csv('test_features.csv')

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

def extract_advanced_features(object_id, metadata_df, data_path):
    features = {}
    
    try:
        lc = load_lightcurve(object_id, metadata_df, data_path)
    except:
        return {'error': 1}
    
    features['error'] = 0
    filters = ['u', 'g', 'r', 'i', 'z', 'y']
    
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) < 10:
            features[f'{filt}_fft_peak_freq'] = 0
            features[f'{filt}_fft_peak_power'] = 0
            continue
        
        filt_data = filt_data.sort_values('Time (MJD)')
        flux = filt_data['Flux'].values
        time = filt_data['Time (MJD)'].values
        
        if len(time) > 3:
            time_regular = np.linspace(time.min(), time.max(), len(time))
            try:
                interp = interp1d(time, flux, kind='linear', fill_value='extrapolate')
                flux_regular = interp(time_regular)
                
                fft = np.fft.fft(flux_regular)
                power = np.abs(fft)**2
                freq = np.fft.fftfreq(len(time_regular), d=np.median(np.diff(time_regular)))
                
                positive_freq_idx = freq > 0
                if np.any(positive_freq_idx):
                    peak_idx = np.argmax(power[positive_freq_idx])
                    features[f'{filt}_fft_peak_freq'] = freq[positive_freq_idx][peak_idx]
                    features[f'{filt}_fft_peak_power'] = power[positive_freq_idx][peak_idx]
                    
                    low_freq_mask = (freq > 0) & (freq < 0.01)
                    features[f'{filt}_fft_low_freq_power'] = np.sum(power[low_freq_mask])
                else:
                    features[f'{filt}_fft_peak_freq'] = 0
                    features[f'{filt}_fft_peak_power'] = 0
                    features[f'{filt}_fft_low_freq_power'] = 0
            except:
                features[f'{filt}_fft_peak_freq'] = 0
                features[f'{filt}_fft_peak_power'] = 0
                features[f'{filt}_fft_low_freq_power'] = 0
        else:
            features[f'{filt}_fft_peak_freq'] = 0
            features[f'{filt}_fft_peak_power'] = 0
            features[f'{filt}_fft_low_freq_power'] = 0
    
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) < 8:
            features[f'{filt}_wavelet_energy'] = 0
            features[f'{filt}_wavelet_entropy'] = 0
            continue
        
        filt_data = filt_data.sort_values('Time (MJD)')
        flux = filt_data['Flux'].values
        
        try:
            import pywt
            coeffs = pywt.wavedec(flux, 'db4', level=min(3, pywt.dwt_max_level(len(flux), 'db4')))
            
            features[f'{filt}_wavelet_energy'] = np.sum([np.sum(c**2) for c in coeffs])
            
            energies = [np.sum(c**2) for c in coeffs]
            total_energy = sum(energies)
            if total_energy > 0:
                probs = [e/total_energy for e in energies]
                features[f'{filt}_wavelet_entropy'] = -np.sum([p * np.log(p + 1e-10) for p in probs])
            else:
                features[f'{filt}_wavelet_entropy'] = 0
                
        except:
            features[f'{filt}_wavelet_energy'] = 0
            features[f'{filt}_wavelet_entropy'] = 0
    
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) < 5:
            features[f'{filt}_gp_smoothness'] = 0
            features[f'{filt}_gp_variability'] = 0
            continue
        
        filt_data = filt_data.sort_values('Time (MJD)')
        flux = filt_data['Flux'].values
        time = filt_data['Time (MJD)'].values
        
        if len(flux) > 1:
            dflux = np.diff(flux)
            dtime = np.diff(time)
            
            rates = dflux / (dtime + 1)
            features[f'{filt}_gp_smoothness'] = 1 / (np.std(rates) + 1)
            
            short_term_var = np.std(dflux[dtime < 10]) if np.any(dtime < 10) else 0
            long_term_var = np.std(dflux[dtime >= 10]) if np.any(dtime >= 10) else 0
            features[f'{filt}_gp_variability'] = long_term_var / (short_term_var + 1)
        else:
            features[f'{filt}_gp_smoothness'] = 0
            features[f'{filt}_gp_variability'] = 0
    
    peak_times = {}
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) == 0:
            continue
        
        if filt_data['Flux'].isna().all():
            continue
        
        try:
            peak_idx = filt_data['Flux'].idxmax()
            
            if pd.isna(peak_idx) or peak_idx not in filt_data.index:
                continue
            
            peak_times[filt] = filt_data.loc[peak_idx, 'Time (MJD)']
        except Exception:
            continue
    
    if 'g' in peak_times and 'r' in peak_times:
        features['peak_time_g_minus_r'] = peak_times['g'] - peak_times['r']
    else:
        features['peak_time_g_minus_r'] = 0
    
    if 'u' in peak_times and 'i' in peak_times:
        features['peak_time_u_minus_i'] = peak_times['u'] - peak_times['i']
    else:
        features['peak_time_u_minus_i'] = 0
    
    if len(peak_times) >= 3:
        features['peak_time_std'] = np.std(list(peak_times.values()))
    else:
        features['peak_time_std'] = 0
    
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) < 10:
            features[f'{filt}_rise_fade_symmetry'] = 0
            continue
        
        filt_data = filt_data.sort_values('Time (MJD)')
        flux = filt_data['Flux'].values
        time = filt_data['Time (MJD)'].values
        
        peak_idx = np.argmax(flux)
        
        if peak_idx > 2 and peak_idx < len(flux) - 2:
            rise_flux = flux[:peak_idx+1]
            rise_time = time[:peak_idx+1]
            
            fade_flux = flux[peak_idx:]
            fade_time = time[peak_idx:]
            
            if len(rise_time) > 2 and len(fade_time) > 2:
                try:
                    rise_rate = np.polyfit(rise_time - rise_time[0], rise_flux, 1)[0]
                    fade_rate = np.polyfit(fade_time - fade_time[0], fade_flux, 1)[0]
                    
                    features[f'{filt}_rise_fade_symmetry'] = -fade_rate / (rise_rate + 1e-10)
                except:
                    features[f'{filt}_rise_fade_symmetry'] = 0
            else:
                features[f'{filt}_rise_fade_symmetry'] = 0
        else:
            features[f'{filt}_rise_fade_symmetry'] = 0
    
    if 'g' in peak_times and 'r' in peak_times:
        g_data = lc[lc['Filter'] == 'g'].sort_values('Time (MJD)')
        r_data = lc[lc['Filter'] == 'r'].sort_values('Time (MJD)')
        
        if len(g_data) > 3 and len(r_data) > 3:
            colors = []
            for phase in [0.25, 0.5, 0.75]:
                g_time = g_data.iloc[int(len(g_data) * phase)]['Time (MJD)']
                r_time = r_data.iloc[int(len(r_data) * phase)]['Time (MJD)']
                
                if abs(g_time - r_time) < 5:
                    g_flux = g_data.iloc[int(len(g_data) * phase)]['Flux']
                    r_flux = r_data.iloc[int(len(r_data) * phase)]['Flux']
                    colors.append(g_flux - r_flux)
            
            if len(colors) >= 2:
                features['color_evolution_std'] = np.std(colors)
                features['color_evolution_trend'] = np.polyfit(range(len(colors)), colors, 1)[0] if len(colors) > 1 else 0
            else:
                features['color_evolution_std'] = 0
                features['color_evolution_trend'] = 0
        else:
            features['color_evolution_std'] = 0
            features['color_evolution_trend'] = 0
    else:
        features['color_evolution_std'] = 0
        features['color_evolution_trend'] = 0
    
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) < 5:
            features[f'{filt}_anderson_statistic'] = 0
            continue
        
        flux = filt_data['Flux'].values
        
        try:
            ad_result = stats.anderson(flux)
            features[f'{filt}_anderson_statistic'] = ad_result.statistic
        except:
            features[f'{filt}_anderson_statistic'] = 0
        
        try:
            sw_result = stats.shapiro(flux)
            features[f'{filt}_shapiro_statistic'] = sw_result.statistic
        except:
            features[f'{filt}_shapiro_statistic'] = 1.0
    
    for filt in filters:
        filt_data = lc[lc['Filter'] == filt].copy()
        
        if len(filt_data) < 5:
            features[f'{filt}_n_outliers'] = 0
            continue
        
        flux = filt_data['Flux'].values
        
        median = np.median(flux)
        mad = np.median(np.abs(flux - median))
        
        if mad > 0:
            modified_z_scores = 0.6745 * (flux - median) / mad
            features[f'{filt}_n_outliers'] = np.sum(np.abs(modified_z_scores) > 3.5)
            features[f'{filt}_outlier_ratio'] = features[f'{filt}_n_outliers'] / len(flux)
        else:
            features[f'{filt}_n_outliers'] = 0
            features[f'{filt}_outlier_ratio'] = 0
    
    return features

train_advanced = []
for idx, row in tqdm(train_log.iterrows(), total=len(train_log)):
    object_id = row['object_id']
    features = extract_advanced_features(object_id, train_log, DATA_PATH)
    features['object_id'] = object_id
    train_advanced.append(features)

train_advanced_df = pd.DataFrame(train_advanced)

test_advanced = []
for idx, row in tqdm(test_log.iterrows(), total=len(test_log)):
    object_id = row['object_id']
    features = extract_advanced_features(object_id, test_log, DATA_PATH)
    features['object_id'] = object_id
    test_advanced.append(features)

test_advanced_df = pd.DataFrame(test_advanced)

train_full = train_basic.merge(train_advanced_df, on='object_id', how='left')
test_full = test_basic.merge(test_advanced_df, on='object_id', how='left')

train_full = train_full.fillna(0)
test_full = test_full.fillna(0)

train_full.to_csv('train_features_advanced.csv', index=False)
test_full.to_csv('test_features_advanced.csv', index=False)

advanced_feature_cols = [col for col in train_advanced_df.columns if col != 'object_id']

X_adv = train_full[advanced_feature_cols]
y = train_full['target']

correlations = X_adv.corrwith(y).abs().sort_values(ascending=False)

X_all = train_full.drop(['object_id', 'target'], axis=1)
X_train, X_val, y_train, y_val = train_test_split(X_all, y, test_size=0.2, stratify=y, random_state=42)

pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()

params = {
    'objective': 'binary',
    'metric': 'binary_logloss',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'scale_pos_weight': pos_weight,
    'verbose': -1
}

train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val)

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,
    valid_sets=[val_data],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
)

feature_importance = pd.DataFrame({
    'feature': X_all.columns,
    'importance': model.feature_importance()
}).sort_values('importance', ascending=False)

advanced_in_top50 = sum([1 for f in feature_importance.head(50)['feature'] if f in advanced_feature_cols])

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

top_adv_feats = correlations.head(10)
axes[0, 0].barh(range(len(top_adv_feats)), top_adv_feats.values)
axes[0, 0].set_yticks(range(len(top_adv_feats)))
axes[0, 0].set_yticklabels(top_adv_feats.index)
axes[0, 0].set_xlabel('Absolute Correlation with Target')
axes[0, 0].set_title('Top 10 Advanced Features by Correlation')
axes[0, 0].invert_yaxis()

feature_importance.head(20).plot(x='feature', y='importance', kind='barh', ax=axes[0, 1], legend=False)
axes[0, 1].set_title('Top 20 Features by Importance (All Features)')
axes[0, 1].invert_yaxis()

if len(correlations) > 0:
    top_feat = correlations.index[0]
    train_full[train_full['target']==0][top_feat].hist(bins=30, alpha=0.5, label='Non-TDE', ax=axes[1, 0], density=True)
    train_full[train_full['target']==1][top_feat].hist(bins=30, alpha=0.5, label='TDE', ax=axes[1, 0], density=True)
    axes[1, 0].set_title(f'Distribution: {top_feat}')
    axes[1, 0].set_xlabel(top_feat)
    axes[1, 0].legend()

feature_types = {
    'Basic': len([f for f in X_all.columns if f not in advanced_feature_cols]),
    'Advanced': len(advanced_feature_cols)
}
axes[1, 1].pie(feature_types.values(), labels=feature_types.keys(), autopct='%1.1f%%', startangle=90)
axes[1, 1].set_title(f'Feature Breakdown (Total: {X_all.shape[1]})')

plt.tight_layout()
plt.savefig('step5_advanced_features.png', dpi=150, bbox_inches='tight')