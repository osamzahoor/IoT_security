!pip install pycryptodome memory_profiler scikit-learn seaborn matplotlib pandas --quiet
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from Crypto.PublicKey import ECC
from Crypto.Cipher import AES
from Crypto.Hash import SHA256
import time
from memory_profiler import memory_usage
import shutil

sns.set(style="whitegrid")

OUT_DIR = '/content/iot_analysis_output'
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# Utilities
# -----------------------
def ensure_df(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)

def save_fig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    return path

def ecc_aes_encrypt_benchmark(msg: bytes, curve: str):
    """
    Returns:
      enc_time (float seconds),
      dec_time (float seconds),
      mem_peak_MB (float MB)
    Measures encryption and decryption separately using real operations.
    """
    enc_time = None
    dec_time = None

    def encrypt_then_decrypt():
        nonlocal enc_time, dec_time
        # Key agreement
        privA = ECC.generate(curve=curve)
        pubB = ECC.generate(curve=curve).public_key()
        shared_point = pubB.pointQ * privA.d
        byte_len = (shared_point.size_in_bits() + 7) // 8
        shared_secret = int(shared_point.x).to_bytes(byte_len, 'big')
        shared_key = SHA256.new(shared_secret).digest()

        # Encryption timing
        t0_enc = time.time()
        cipher = AES.new(shared_key, AES.MODE_EAX)
        nonce = cipher.nonce
        ciphertext, tag = cipher.encrypt_and_digest(msg)
        t1_enc = time.time()
        enc_time = t1_enc - t0_enc

        # Decryption timing
        t0_dec = time.time()
        cipher_dec = AES.new(shared_key, AES.MODE_EAX, nonce=nonce)
        _ = cipher_dec.decrypt_and_verify(ciphertext, tag)
        t1_dec = time.time()
        dec_time = t1_dec - t0_dec

        return enc_time, dec_time

    # measure memory while running the encryption+decryption function (memory_usage returns MB samples)
    mem_profile = memory_usage((encrypt_then_decrypt,), max_iterations=1, interval=0.001)
    mem_peak_MB = (max(mem_profile) - min(mem_profile))
    # call again to collect deterministic times
    enc_time, dec_time = encrypt_then_decrypt()
    return enc_time, dec_time, mem_peak_MB

# -----------------------
# Load and preprocess
# -----------------------
df = ensure_df('/content/iot_traffic_data.csv')
orig_rows = len(df)

# Basic cleaning
if 'Timestamp' in df.columns:
    df = df.drop(columns=['Timestamp'])
for col in ['Src_IP', 'Dst_IP']:
    if col in df.columns:
        df = df.drop(columns=[col])
if 'Flags' in df.columns:
    df['Flags'] = df['Flags'].fillna('None')

cat_cols = [c for c in ['Device_Type', 'Protocol', 'Activity', 'Flags'] if c in df.columns]
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

if 'Label' not in df_encoded.columns:
    raise ValueError('Label column not found in dataset; required for evaluation (0=normal, 1=anomaly).')

X = df_encoded.drop(columns=['Label'])
y = df_encoded['Label']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)
reduced_dims = X_pca.shape[1]

# -----------------------
# Isolation Forest
# -----------------------
contamination = float(y.sum()) / len(y) if len(y) > 0 else 0.0
iso = IsolationForest(contamination=contamination, random_state=42)
iso.fit(X_pca)

anomaly_score = iso.decision_function(X_pca)
pred_iso = iso.predict(X_pca)
pred_iso = np.where(pred_iso == 1, 0, 1)

cm_iso = confusion_matrix(y, pred_iso)
report_iso = classification_report(y, pred_iso, output_dict=True)

fpr_iso, tpr_iso, _ = roc_curve(y, -anomaly_score)
roc_auc_iso = auc(fpr_iso, tpr_iso)
precision_iso, recall_iso, _ = precision_recall_curve(y, -anomaly_score)
pr_auc_iso = auc(recall_iso, precision_iso)

# -----------------------
# One-Class SVM baseline
# -----------------------
X_train = X_pca[y == 0]
ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=contamination)
ocsvm.fit(X_train)

pred_ocsvm = ocsvm.predict(X_pca)
pred_ocsvm = np.where(pred_ocsvm == 1, 0, 1)

cm_ocsvm = confusion_matrix(y, pred_ocsvm)
report_ocsvm = classification_report(y, pred_ocsvm, output_dict=True)

fpr_o, tpr_o, _ = roc_curve(y, -ocsvm.decision_function(X_pca))
roc_auc_ocsvm = auc(fpr_o, tpr_o)
precision_o, recall_o, _ = precision_recall_curve(y, -ocsvm.decision_function(X_pca))
pr_auc_ocsvm = auc(recall_o, precision_o)

# -----------------------
# ECC-AES benchmarking
# -----------------------
normal_samples = X[y == 0]
n_samples = min(30, len(normal_samples))
if n_samples == 0:
    raise ValueError('No normal samples available for ECC benchmarking.')
normal_samples = normal_samples.sample(n=n_samples, random_state=42)

results = []
for curve in ['P-256', 'P-521']:
    for _, row in normal_samples.iterrows():
        msg = row.to_numpy().tobytes()
        enc_t, dec_t, mem_mb = ecc_aes_encrypt_benchmark(msg, curve)
        results.append({
            'curve': curve,
            'enc_time_s': enc_t,
            'dec_time_s': dec_t,
            'memory_peak_MB': mem_mb
        })

df_ecc = pd.DataFrame(results)
df_ecc.to_csv(os.path.join(OUT_DIR, 'ecc_benchmark_raw.csv'), index=False)

# Convert times for plotting
df_ecc['enc_time_ms'] = df_ecc['enc_time_s'] * 1000
df_ecc['dec_time_ms'] = df_ecc['dec_time_s'] * 1000

# -----------------------
# Save figures (main + supplementary)
# -----------------------
# Confusion matrices
fig1 = plt.figure(figsize=(6,5))
sns.heatmap(cm_iso, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal','Anomaly'], yticklabels=['Normal','Anomaly'])
plt.title('Isolation Forest Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('True')
path_cm_iso = save_fig(fig1, 'confusion_iso.png')

fig2 = plt.figure(figsize=(6,5))
sns.heatmap(cm_ocsvm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Normal','Anomaly'], yticklabels=['Normal','Anomaly'])
plt.title('One-Class SVM Confusion Matrix'); plt.xlabel('Predicted'); plt.ylabel('True')
path_cm_ocsvm = save_fig(fig2, 'confusion_ocsvm.png')

# Anomaly score scatter + moving average
fig3 = plt.figure(figsize=(14,6))
indices = np.arange(len(X_pca))
plt.scatter(indices, anomaly_score, c=pred_iso, cmap='bwr', s=15, alpha=0.7)
ma = pd.Series(anomaly_score).rolling(window=50, min_periods=1).mean()
plt.plot(indices, ma, linestyle='--', label='Moving Average (window=50)')
plt.axhline(0, color='gray', linestyle='--')
plt.title('Isolation Forest Anomaly Scores'); plt.xlabel('Sample Index'); plt.ylabel('Anomaly Score'); plt.legend()
path_score = save_fig(fig3, 'anomaly_scores.png')

# True vs Predicted
fig4 = plt.figure(figsize=(14,4))
plt.plot(y.values, color='black', label='True Label')
plt.plot(pred_iso, linestyle='--', color='red', label='IsolationForest Predicted')
plt.plot(pred_ocsvm, linestyle=':', color='green', label='OCSVM Predicted')
plt.title('True vs Predicted Anomalies'); plt.xlabel('Sample Index'); plt.ylabel('Anomaly (1 = Yes)'); plt.legend()
path_truepred = save_fig(fig4, 'true_vs_predicted.png')

# ECC boxplots
fig5 = plt.figure(figsize=(8,5))
sns.boxplot(data=df_ecc, x='curve', y='enc_time_s')
plt.title('ECC-AES Encryption Time Comparison (seconds)'); plt.ylabel('Encryption time (s)')
path_ecc_time = save_fig(fig5, 'ecc_time_box.png')

fig6 = plt.figure(figsize=(8,5))
sns.boxplot(data=df_ecc, x='curve', y='memory_peak_MB')
plt.title('ECC-AES Memory Usage Comparison (MB)'); plt.ylabel('Memory peak (MB)')
path_ecc_mem = save_fig(fig6, 'ecc_mem_box.png')

# Improved bar charts: time and memory (actual measured)
time_means = df_ecc.groupby('curve')[['enc_time_ms','dec_time_ms']].mean().reset_index()
mem_means = df_ecc.groupby('curve')['memory_peak_MB'].mean().reset_index()

time_df = pd.melt(time_means, id_vars=['curve'], value_vars=['enc_time_ms','dec_time_ms'],
                  var_name='operation', value_name='time_ms')
time_df['operation'] = time_df['operation'].map({'enc_time_ms':'Encryption', 'dec_time_ms':'Decryption'})

fig12 = plt.figure(figsize=(7,5))
sns.barplot(data=time_df, x='curve', y='time_ms', hue='operation', palette='Set2', edgecolor='black')
plt.title('ECC: Encryption vs Decryption Time (mean, ms)'); plt.xlabel('Curve'); plt.ylabel('Time (ms)')
plt.grid(axis='y', linestyle='--', alpha=0.6); plt.tight_layout()
path_ecc_time_bar = save_fig(fig12, 'ecc_time_encryption_vs_decryption_bar.png')

fig13 = plt.figure(figsize=(6,5))
sns.barplot(data=mem_means, x='curve', y='memory_peak_MB', palette='Set3', edgecolor='black')
plt.title('ECC: Average Peak Memory Usage by Curve (MB)'); plt.xlabel('Curve'); plt.ylabel('Memory (MB)')
plt.grid(axis='y', linestyle='--', alpha=0.6); plt.tight_layout()
path_ecc_mem_bar = save_fig(fig13, 'ecc_memory_usage_bar.png')

# Supplementary graphs (counts, pie, line, ROC)
counts_df = pd.DataFrame({'True': ['Normal','Anomaly'], 'Count':[int((y==0).sum()), int((y==1).sum())]})
fig7 = plt.figure(figsize=(6,4)); sns.barplot(data=counts_df, x='True', y='Count'); plt.title('Dataset True Class Distribution')
path_bar_true = save_fig(fig7, 'bar_true_distribution.png')

pred_counts = pd.Series(pred_iso).value_counts().sort_index()
fig8 = plt.figure(figsize=(6,4)); plt.bar(['Normal','Anomaly'], pred_counts.values); plt.title('IsolationForest Predicted Class Counts')
path_bar_pred = save_fig(fig8, 'bar_pred_counts.png')

fig9 = plt.figure(figsize=(6,6)); plt.pie(pred_counts.values, labels=['Normal','Anomaly'], autopct='%1.1f%%', startangle=90); plt.title('Predicted Class Proportions (IsolationForest)')
path_pie = save_fig(fig9, 'pie_pred_proportions.png')

fig10 = plt.figure(figsize=(8,5)); means_line = df_ecc.groupby('curve')['enc_time_s'].mean(); plt.plot(means_line.index, means_line.values, marker='o'); plt.title('Average Encryption Time by Curve (s)'); plt.xlabel('ECC Curve'); plt.ylabel('Time (s)')
path_line_ecc = save_fig(fig10, 'line_ecc_time.png')

fig11 = plt.figure(figsize=(6,5)); plt.plot(fpr_iso, tpr_iso, label=f'IsolationForest (AUC={roc_auc_iso:.3f})'); plt.plot(fpr_o, tpr_o, label=f'OCSVM (AUC={roc_auc_ocsvm:.3f})'); plt.plot([0,1],[0,1], linestyle='--', color='gray'); plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.title('ROC Curves'); plt.legend()
path_roc = save_fig(fig11, 'roc_curves.png')

# -----------------------
# Tables saved as CSV for report
# -----------------------
pd.DataFrame(report_iso).T.to_csv(os.path.join(OUT_DIR, 'classification_report_iso.csv'))
pd.DataFrame(report_ocsvm).T.to_csv(os.path.join(OUT_DIR, 'classification_report_ocsvm.csv'))
cm_df_iso = pd.DataFrame(cm_iso, index=['True_Normal','True_Anomaly'], columns=['Pred_Normal','Pred_Anomaly'])
cm_df_iso.to_csv(os.path.join(OUT_DIR, 'confusion_matrix_iso.csv'))
cm_df_ocsvm = pd.DataFrame(cm_ocsvm, index=['True_Normal','True_Anomaly'], columns=['Pred_Normal','Pred_Anomaly'])
cm_df_ocsvm.to_csv(os.path.join(OUT_DIR, 'confusion_matrix_ocsvm.csv'))
df_ecc.to_csv(os.path.join(OUT_DIR, 'ecc_benchmark_results.csv'), index=False)

# -----------------------
# Generate textual summary (markdown)
# -----------------------
md_path = os.path.join(OUT_DIR, 'report_section_results.md')
with open(md_path, 'w') as f:
    f.write('# Results — Isolation Forest, OCSVM Baseline, and ECC-AES Benchmarking\n\n')
    f.write(f'*Dataset:* /content/iot_traffic_data.csv ({orig_rows} rows). PCA reduced to {reduced_dims} dimensions (95% variance).\n\n')
    f.write('## Isolation Forest (Unsupervised Anomaly Detection)\n')
    f.write(f'- Contamination (anomaly fraction): {contamination:.4f}\n\n')
    f.write('### Confusion Matrix (Isolation Forest)\n'); f.write(cm_df_iso.to_markdown() + '\n\n')
    f.write('### Metrics (class = Anomaly = 1)\n')
    f.write(f"- Precision: {report_iso['1']['precision']:.3f}\n")
    f.write(f"- Recall: {report_iso['1']['recall']:.3f}\n")
    f.write(f"- F1-score: {report_iso['1']['f1-score']:.3f}\n")
    f.write(f"- ROC AUC: {roc_auc_iso:.3f}\n")
    f.write(f"- PR AUC: {pr_auc_iso:.3f}\n\n")
    f.write('## One-Class SVM (Baseline)\n'); f.write(cm_df_ocsvm.to_markdown() + '\n\n')
    f.write('### Metrics (class = Anomaly = 1)\n')
    f.write(f"- Precision: {report_ocsvm['1']['precision']:.3f}\n")
    f.write(f"- Recall: {report_ocsvm['1']['recall']:.3f}\n")
    f.write(f"- F1-score: {report_ocsvm['1']['f1-score']:.3f}\n")
    f.write(f"- ROC AUC: {roc_auc_ocsvm:.3f}\n")
    f.write(f"- PR AUC: {pr_auc_ocsvm:.3f}\n\n")
    f.write('## ECC-AES Benchmarking (P-256 vs P-521)\n')
    mean_enc_s_p256 = df_ecc[df_ecc['curve']=='P-256']['enc_time_s'].mean()
    mean_dec_s_p256 = df_ecc[df_ecc['curve']=='P-256']['dec_time_s'].mean()
    mean_enc_s_p521 = df_ecc[df_ecc['curve']=='P-521']['enc_time_s'].mean()
    mean_dec_s_p521 = df_ecc[df_ecc['curve']=='P-521']['dec_time_s'].mean()
    mean_mem_p256 = df_ecc[df_ecc['curve']=='P-256']['memory_peak_MB'].mean()
    mean_mem_p521 = df_ecc[df_ecc['curve']=='P-521']['memory_peak_MB'].mean()
    f.write(f'- Samples used for benchmarking: {n_samples}\n\n')
    f.write(pd.DataFrame({
        'Metric':['AvgEncTime_s','AvgDecTime_s','AvgMemory_MB'],
        'P-256':[mean_enc_s_p256, mean_dec_s_p256, mean_mem_p256],
        'P-521':[mean_enc_s_p521, mean_dec_s_p521, mean_mem_p521]
    }).to_markdown())
    f.write('\n\n')
    f.write('Refer to saved PNGs for plots and ecc_benchmark_results.csv for raw values.\n')

# -----------------------
# Console output: human-friendly summary
# -----------------------
print("\n" + "="*60)
print("          SMART HOME IOT: RESULTS SUMMARY (console)")
print("="*60 + "\n")

# Dataset + PCA
print(f"Dataset path: /content/iot_traffic_data.csv    (rows = {orig_rows})")
print(f"PCA reduced to {reduced_dims} components (95% variance)\n")

# Class distribution
print("Class counts (true):")
print(pd.Series(y).value_counts().to_string())
print("")

# Isolation Forest - confusion + metrics
print("Isolation Forest - Confusion Matrix:")
print(cm_df_iso.to_string())
print("\nIsolation Forest - Classification Report (Anomaly class = 1):")
iso_df = pd.DataFrame(report_iso).T
print(iso_df[['precision','recall','f1-score']].to_string())
print(f"\nROC AUC (IsolationForest): {roc_auc_iso:.4f}   |   PR AUC: {pr_auc_iso:.4f}\n")

# One-Class SVM - confusion + metrics
cm_df_ocsvm_print = pd.DataFrame(cm_ocsvm, index=['True_Normal','True_Anomaly'], columns=['Pred_Normal','Pred_Anomaly'])
print("One-Class SVM - Confusion Matrix:")
print(cm_df_ocsvm_print.to_string())
print("\nOCSVM - Classification Report (Anomaly class = 1):")
ocsvm_df = pd.DataFrame(report_ocsvm).T
print(ocsvm_df[['precision','recall','f1-score']].to_string())
print(f"\nROC AUC (OCSVM): {roc_auc_ocsvm:.4f}   |   PR AUC: {pr_auc_ocsvm:.4f}\n")

# ECC: print measured stats
print("ECC-AES Benchmarking (actual measured values):")
ecc_summary = df_ecc.groupby('curve').agg({
    'enc_time_s': ['mean','std','count'],
    'dec_time_s': ['mean','std'],
    'memory_peak_MB': ['mean','std']
})
# tidy print
ecc_summary.columns = ['_'.join(col).strip() for col in ecc_summary.columns.values]
print(ecc_summary.to_string())
print("\nDerived (means converted):")
for curve in ecc_summary.index:
    mean_enc_ms = ecc_summary.loc[curve,'enc_time_s_mean'] * 1000
    mean_dec_ms = ecc_summary.loc[curve,'dec_time_s_mean'] * 1000
    mean_mem_mb = ecc_summary.loc[curve,'memory_peak_MB_mean']
    print(f"- {curve}: enc = {mean_enc_ms:.3f} ms | dec = {mean_dec_ms:.3f} ms | memory peak = {mean_mem_mb:.3f} MB")

print("\nSaved figures (PNG) and CSVs in:", OUT_DIR)
saved_files = [
    path_cm_iso, path_cm_ocsvm, path_score, path_truepred, path_ecc_time, path_ecc_mem,
    path_ecc_time_bar, path_ecc_mem_bar, path_bar_true, path_bar_pred, path_pie, path_line_ecc, path_roc,
    os.path.join(OUT_DIR, 'ecc_benchmark_raw.csv'),
    os.path.join(OUT_DIR, 'ecc_benchmark_results.csv'),
    os.path.join(OUT_DIR, 'predictions_combined.csv') if 'predictions_combined.csv' in os.listdir(OUT_DIR) else None
]
# filter None and duplicates
saved_files = [p for p in saved_files if p and os.path.exists(p)]
for p in saved_files:
    print(" -", p)

# Save combined predictions CSV
out_df = df_encoded.copy()
out_df['predicted_iso'] = pred_iso
out_df['predicted_ocsvm'] = pred_ocsvm
predictions_path = os.path.join(OUT_DIR, 'predictions_combined.csv')
out_df.to_csv(predictions_path, index=False)

# Zip the output directory (no auto-download)
zip_path = "/content/iot_analysis_output.zip"
shutil.make_archive("/content/iot_analysis_output", 'zip', OUT_DIR)
print(f"\nZipped results saved to: {zip_path}")
print("You can download the ZIP from the Colab file browser or via this path.\n")
import matplotlib.pyplot as plt
import numpy as np

# Compute averages from ECC benchmark results
mean_enc_p256 = df_ecc[df_ecc['curve']=='P-256']['enc_time_ms'].mean()
mean_dec_p256 = df_ecc[df_ecc['curve']=='P-256']['dec_time_ms'].mean()
mean_enc_p521 = df_ecc[df_ecc['curve']=='P-521']['enc_time_ms'].mean()
mean_dec_p521 = df_ecc[df_ecc['curve']=='P-521']['dec_time_ms'].mean()

curves = ['P-256', 'P-521']
enc_times = [mean_enc_p256, mean_enc_p521]
dec_times = [mean_dec_p256, mean_dec_p521]

x = np.arange(len(curves))
width = 0.35

fig, ax = plt.subplots()
bars1 = ax.bar(x - width/2, enc_times, width, label='Encryption', color='skyblue')
bars2 = ax.bar(x + width/2, dec_times, width, label='Decryption', color='salmon')

ax.set_ylabel('Time (ms)')
ax.set_title('Encryption vs Decryption Time Comparison')
ax.set_xticks(x)
ax.set_xticklabels(curves)
ax.legend()
ax.bar_label(bars1, fmt='%.3f', padding=3)
ax.bar_label(bars2, fmt='%.3f', padding=3)

plt.tight_layout()
plt.savefig("encryption_vs_decryption.png", dpi=300)
plt.show()


