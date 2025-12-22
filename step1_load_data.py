import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = Path('data/')

train_log = pd.read_csv(DATA_PATH / 'train_log.csv')
test_log = pd.read_csv(DATA_PATH / 'test_log.csv')
sample_sub = pd.read_csv(DATA_PATH / 'sample_submission.csv')

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

axes[0, 0].bar(['Non-TDE', 'TDE'], train_log['target'].value_counts().values)
axes[0, 0].set_title('Class Distribution')
axes[0, 0].set_ylabel('Count')
for i, v in enumerate(train_log['target'].value_counts().values):
    axes[0, 0].text(i, v, str(v), ha='center', va='bottom')

train_log.boxplot(column='Z', by='target', ax=axes[0, 1])
axes[0, 1].set_title('Redshift Distribution by Target')
axes[0, 1].set_xlabel('Target (0=Non-TDE, 1=TDE)')

train_log.boxplot(column='EBV', by='target', ax=axes[0, 2])
axes[0, 2].set_title('Extinction (EBV) by Target')
axes[0, 2].set_xlabel('Target')

top_spectypes = train_log['SpecType'].value_counts().head(10)
axes[1, 0].barh(range(len(top_spectypes)), top_spectypes.values)
axes[1, 0].set_yticks(range(len(top_spectypes)))
axes[1, 0].set_yticklabels(top_spectypes.index)
axes[1, 0].set_title('Top 10 Spectroscopic Types')
axes[1, 0].set_xlabel('Count')

axes[1, 1].hist(train_log['Z'], bins=50, alpha=0.7, label='Train', color='blue')
axes[1, 1].hist(test_log['Z'], bins=50, alpha=0.7, label='Test', color='orange')
axes[1, 1].set_title('Redshift Distribution (Train vs Test)')
axes[1, 1].set_xlabel('Redshift (Z)')
axes[1, 1].legend()

axes[1, 2].hist(test_log['Z_err'].dropna(), bins=50, color='red', alpha=0.7)
axes[1, 2].set_title('Test Set Redshift Error')
axes[1, 2].set_xlabel('Z_err')

plt.tight_layout()
plt.savefig('step1_data_overview.png', dpi=150, bbox_inches='tight')

tde_id = train_log[train_log['target'] == 1].iloc[0]['object_id']
non_tde_id = train_log[train_log['target'] == 0].iloc[0]['object_id']

def load_lightcurve(object_id, metadata_df, data_path):
    split = metadata_df[metadata_df['object_id'] == object_id]['split'].values[0]
    
    if object_id in train_log['object_id'].values:
        file_path = data_path / split / 'train_full_lightcurves.csv'
    else:
        file_path = data_path / split / 'test_full_lightcurves.csv'
    
    lc = pd.read_csv(file_path)
    lc = lc[lc['object_id'] == object_id].copy()
    
    return lc

tde_lc = load_lightcurve(tde_id, train_log, DATA_PATH)
non_tde_lc = load_lightcurve(non_tde_id, train_log, DATA_PATH)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

filters = ['u', 'g', 'r', 'i', 'z', 'y']
colors = ['purple', 'green', 'red', 'orange', 'brown', 'pink']

for filt, color in zip(filters, colors):
    data = tde_lc[tde_lc['Filter'] == filt]
    if len(data) > 0:
        axes[0].errorbar(data['Time (MJD)'], data['Flux'], 
                       yerr=data['Flux_err'], fmt='o-', 
                       label=f'Filter {filt}', color=color, alpha=0.7)

axes[0].set_title(f'TDE: {tde_id}')
axes[0].set_xlabel('Time (MJD)')
axes[0].set_ylabel('Flux (μJy)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

for filt, color in zip(filters, colors):
    data = non_tde_lc[non_tde_lc['Filter'] == filt]
    if len(data) > 0:
        axes[1].errorbar(data['Time (MJD)'], data['Flux'], 
                       yerr=data['Flux_err'], fmt='o-', 
                       label=f'Filter {filt}', color=color, alpha=0.7)

axes[1].set_title(f'Non-TDE: {non_tde_id}')
axes[1].set_xlabel('Time (MJD)')
axes[1].set_ylabel('Flux (μJy)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('step1_lightcurve_examples.png', dpi=150, bbox_inches='tight')