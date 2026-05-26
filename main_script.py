"""
=============================================================================
Smart Irrigation Water Requirement Prediction
Course: Artificial Neural Networks
=============================================================================
Description:
    This script implements a full ANN-based classification pipeline to predict
    Irrigation_Need (Low / Medium / High) using the Smart Irrigation dataset.

Pipeline:
    1. Data Loading & Exploratory Data Analysis (EDA)
    2. Preprocessing: Label Encoding + Standard Scaling
    3. Feature Selection: Correlation & Feature Importance (Random Forest)
    4. Shallow ANN (MLPClassifier) with Hyperparameter Tuning (GridSearchCV)
    5. K-Fold Cross Validation
    6. Performance Evaluation: Accuracy, F1, Classification Report, Confusion Matrix
    7. Visualization: Class distribution, Correlation heatmap, Confusion matrix,
                      Feature importance, Loss curve, CV results
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                    # Non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score,
                              classification_report, confusion_matrix,
                              ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 1. PATHS & SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH   = './data.csv' #TODO: replace with ./sampled_1000.csv for quick testing
OUTPUT_DIR  = './outputs'
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)   # Create output folder if missing

np.random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING & EDA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1 — DATA LOADING & EDA")
print("=" * 60)

df = pd.read_csv(DATA_PATH)

print(f"\n[INFO] Dataset shape : {df.shape}")
print(f"[INFO] Missing values: {df.isnull().sum().sum()}")
print("\n[INFO] Target class distribution:")
print(df['Irrigation_Need'].value_counts())
print("\n[INFO] Column dtypes:")
print(df.dtypes)
print("\n[INFO] Descriptive statistics (numerical):")
print(df.describe().to_string())

# ── Plot 1: Class Distribution ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
class_counts = df['Irrigation_Need'].value_counts()
colors = ['#4CAF50', '#2196F3', '#FF5722']
bars = ax.bar(class_counts.index, class_counts.values, color=colors, edgecolor='black')
for bar, count in zip(bars, class_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
            str(count), ha='center', va='bottom', fontweight='bold')
ax.set_title('Target Class Distribution: Irrigation Need', fontsize=13)
ax.set_xlabel('Irrigation Need Class')
ax.set_ylabel('Sample Count')
ax.set_ylim(0, class_counts.max() * 1.15)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig1_class_distribution.png', dpi=150)
plt.close()
print(f"\n[SAVED] fig1_class_distribution.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 — PREPROCESSING")
print("=" * 60)

df_enc = df.copy()

# ── 3a. Label Encoding for all categorical columns ──────────────────────────
#    Each unique string category is mapped to an integer (0, 1, 2, ...)
categorical_cols = df_enc.select_dtypes(include='object').columns.tolist()
categorical_cols.remove('Irrigation_Need')   # Target is handled separately

label_encoders = {}    # Store encoders to allow inverse-transform later

for col in categorical_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col])
    label_encoders[col] = le
    print(f"[ENCODED] {col}: {list(le.classes_)}")

# ── 3b. Encode target variable ───────────────────────────────────────────────
target_encoder = LabelEncoder()
df_enc['Irrigation_Need'] = target_encoder.fit_transform(df_enc['Irrigation_Need'])
print(f"\n[TARGET]  Irrigation_Need mapping: "
      f"{dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")

# ── 3c. Split features and target ────────────────────────────────────────────
X = df_enc.drop(columns=['Irrigation_Need'])
y = df_enc['Irrigation_Need']

print(f"\n[INFO] Feature matrix shape : {X.shape}")
print(f"[INFO] Target vector shape  : {y.shape}")

# ── 3d. Train / Test split (80 / 20, stratified) ─────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
)
print(f"[INFO] Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ── 3e. Standard Scaling ─────────────────────────────────────────────────────
#    Fit scaler ONLY on training data to avoid data leakage
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("[INFO] Standard scaling applied (mean=0, std=1).")

# ── Plot 2: Correlation Heatmap (numerical features only) ───────────────────
num_cols = df_enc.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df_enc[num_cols].corr()

fig, ax = plt.subplots(figsize=(14, 10))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, ax=ax, annot_kws={'size': 7})
ax.set_title('Feature Correlation Heatmap', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig2_correlation_heatmap.png', dpi=150)
plt.close()
print(f"[SAVED] fig2_correlation_heatmap.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE SELECTION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 — FEATURE SELECTION")
print("=" * 60)

# ── 4a. Random Forest Feature Importance ─────────────────────────────────────
#    A quick Random Forest is trained to rank features by impurity-based importance.
rf_selector = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
rf_selector.fit(X_train_sc, y_train)

importances = pd.Series(rf_selector.feature_importances_, index=X.columns)
importances_sorted = importances.sort_values(ascending=False)

print("\n[INFO] Feature importances (Random Forest):")
print(importances_sorted.to_string())

# Select features above the mean importance threshold
mean_importance = importances.mean()
selected_features = importances[importances >= mean_importance].index.tolist()
print(f"\n[INFO] Mean importance threshold : {mean_importance:.4f}")
print(f"[INFO] Selected features ({len(selected_features)}): {selected_features}")

# ── Plot 3: Feature Importance Bar Chart ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
importances_sorted.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
ax.axhline(mean_importance, color='red', linestyle='--', linewidth=1.5,
           label=f'Mean threshold ({mean_importance:.3f})')
ax.set_title('Random Forest Feature Importances', fontsize=13)
ax.set_xlabel('Feature')
ax.set_ylabel('Importance Score')
ax.legend()
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig3_feature_importance.png', dpi=150)
plt.close()
print(f"[SAVED] fig3_feature_importance.png")

# ── 4b. Apply feature selection ──────────────────────────────────────────────
X_train_sel = pd.DataFrame(X_train_sc, columns=X.columns)[selected_features].values
X_test_sel  = pd.DataFrame(X_test_sc,  columns=X.columns)[selected_features].values

print(f"[INFO] Reduced feature matrix: {X_train_sel.shape[1]} features retained.")

# ─────────────────────────────────────────────────────────────────────────────
# 5. HYPERPARAMETER TUNING WITH GridSearchCV
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4 — HYPERPARAMETER TUNING (GridSearchCV)")
print("=" * 60)

# ── Parameter grid (shallow ANN: 1–2 hidden layers, no deep learning) ────────
param_grid = {
    'hidden_layer_sizes': [
        (64,),           # 1 hidden layer, 64 neurons
        (128,),          # 1 hidden layer, 128 neurons
        (64, 32),        # 2 hidden layers
        (128, 64),       # 2 hidden layers
    ],
    'activation'        : ['relu', 'tanh'],
    'alpha'             : [0.0001, 0.001],    # L2 regularization
    'learning_rate_init': [0.001, 0.01],
}

# Stratified 5-fold CV inside GridSearch
inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

base_mlp = MLPClassifier(
    solver='adam',
    max_iter=300,
    early_stopping=True,   # Stop if validation loss stops improving
    validation_fraction=0.1,
    random_state=RANDOM_SEED
)

print("[INFO] Running GridSearchCV (this may take a few minutes)...")
grid_search = GridSearchCV(
    estimator=base_mlp,
    param_grid=param_grid,
    cv=inner_cv,
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_sel, y_train)

best_params = grid_search.best_params_
print(f"\n[RESULT] Best hyperparameters : {best_params}")
print(f"[RESULT] Best CV F1 (weighted): {grid_search.best_score_:.4f}")

# Save grid search results to CSV for reference
cv_results_df = pd.DataFrame(grid_search.cv_results_)
cv_results_df.to_csv(f'{OUTPUT_DIR}/grid_search_results.csv', index=False)
print(f"[SAVED] grid_search_results.csv")

# ─────────────────────────────────────────────────────────────────────────────
# 6. FINAL MODEL — K-FOLD CROSS VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 — K-FOLD CROSS VALIDATION (k=10)")
print("=" * 60)

# Build the final ANN with best hyperparameters
best_mlp = MLPClassifier(
    hidden_layer_sizes=best_params['hidden_layer_sizes'],
    activation=best_params['activation'],
    alpha=best_params['alpha'],
    learning_rate_init=best_params['learning_rate_init'],
    solver='adam',
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=RANDOM_SEED
)

# 10-fold stratified cross validation on the FULL training set
outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED)

# Prepare full scaled & selected feature set for CV
X_all_sc  = scaler.transform(X)
X_all_sel = pd.DataFrame(X_all_sc, columns=X.columns)[selected_features].values

cv_acc = cross_val_score(best_mlp, X_all_sel, y,
                         cv=outer_cv, scoring='accuracy', n_jobs=-1)
cv_f1  = cross_val_score(best_mlp, X_all_sel, y,
                         cv=outer_cv, scoring='f1_weighted', n_jobs=-1)

print(f"\n[CV] Accuracy  per fold: {np.round(cv_acc, 4)}")
print(f"[CV] F1-weighted per fold: {np.round(cv_f1, 4)}")
print(f"\n[CV] Mean Accuracy  : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
print(f"[CV] Mean F1-weighted: {cv_f1.mean():.4f}  ± {cv_f1.std():.4f}")

# ── Plot 4: K-Fold CV Accuracy per Fold ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
folds = range(1, 11)
ax.plot(folds, cv_acc, marker='o', color='steelblue', label='Accuracy')
ax.plot(folds, cv_f1,  marker='s', color='darkorange', label='F1-weighted')
ax.axhline(cv_acc.mean(), linestyle='--', color='steelblue', alpha=0.6,
           label=f'Mean Acc={cv_acc.mean():.3f}')
ax.axhline(cv_f1.mean(),  linestyle='--', color='darkorange', alpha=0.6,
           label=f'Mean F1={cv_f1.mean():.3f}')
ax.set_title('10-Fold Stratified Cross Validation Results', fontsize=13)
ax.set_xlabel('Fold')
ax.set_ylabel('Score')
ax.set_xticks(folds)
ax.legend()
ax.set_ylim(0.5, 1.05)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig4_kfold_cv_results.png', dpi=150)
plt.close()
print(f"[SAVED] fig4_kfold_cv_results.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7. TRAIN FINAL MODEL & EVALUATE ON TEST SET
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6 — FINAL MODEL TRAINING & TEST EVALUATION")
print("=" * 60)

# Re-instantiate to get a fresh model for final training + loss curve
final_mlp = MLPClassifier(
    hidden_layer_sizes=best_params['hidden_layer_sizes'],
    activation=best_params['activation'],
    alpha=best_params['alpha'],
    learning_rate_init=best_params['learning_rate_init'],
    solver='adam',
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    random_state=RANDOM_SEED
)

final_mlp.fit(X_train_sel, y_train)

# ── Test set predictions ──────────────────────────────────────────────────────
y_pred = final_mlp.predict(X_test_sel)

test_acc = accuracy_score(y_test, y_pred)
test_f1  = f1_score(y_test, y_pred, average='weighted')
test_f1_macro = f1_score(y_test, y_pred, average='macro')

print(f"\n[TEST] Accuracy       : {test_acc:.4f}")
print(f"[TEST] F1 (weighted)  : {test_f1:.4f}")
print(f"[TEST] F1 (macro)     : {test_f1_macro:.4f}")
print("\n[TEST] Classification Report:")
print(classification_report(y_test, y_pred,
                             target_names=target_encoder.classes_))

# ── Plot 5: Confusion Matrix ──────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=target_encoder.classes_)
disp.plot(ax=ax, colorbar=True, cmap='Blues')
ax.set_title('Confusion Matrix — Test Set', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig5_confusion_matrix.png', dpi=150)
plt.close()
print(f"\n[SAVED] fig5_confusion_matrix.png")

# ── Plot 6: Training Loss Curve ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(final_mlp.loss_curve_, label='Training Loss', color='steelblue')
if hasattr(final_mlp, 'validation_scores_'):
    # validation_scores_ holds accuracy when early_stopping=True
    ax2 = ax.twinx()
    ax2.plot(final_mlp.validation_scores_, label='Validation Accuracy',
             color='darkorange', linestyle='--')
    ax2.set_ylabel('Validation Accuracy')
    ax2.legend(loc='center right')
ax.set_title('ANN Training Loss Curve', fontsize=13)
ax.set_xlabel('Iteration (Epoch)')
ax.set_ylabel('Loss')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig6_loss_curve.png', dpi=150)
plt.close()
print(f"[SAVED] fig6_loss_curve.png")

# ── Plot 7: GridSearch — Top-10 Configurations by F1 ─────────────────────────
top10 = cv_results_df.nlargest(10, 'mean_test_score')[
    ['param_hidden_layer_sizes', 'param_activation',
     'param_alpha', 'param_learning_rate_init', 'mean_test_score', 'std_test_score']
]
top10['config'] = (top10['param_hidden_layer_sizes'].astype(str) + '\n' +
                   top10['param_activation'] + '\nα=' +
                   top10['param_alpha'].astype(str))

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(range(len(top10)), top10['mean_test_score'].values,
        xerr=top10['std_test_score'].values,
        color='steelblue', edgecolor='black', capsize=4)
ax.set_yticks(range(len(top10)))
ax.set_yticklabels(top10['config'].values, fontsize=8)
ax.set_xlabel('Mean CV F1-weighted Score')
ax.set_title('Top-10 GridSearch Configurations', fontsize=13)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig7_gridsearch_top10.png', dpi=150)
plt.close()
print(f"[SAVED] fig7_gridsearch_top10.png")

# ─────────────────────────────────────────────────────────────────────────────
# 8. ABLATION STUDY — Compare Architectures
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7 — ABLATION STUDY (Architecture Comparison)")
print("=" * 60)

architectures = {
    'MLP(64)':     (64,),
    'MLP(128)':    (128,),
    'MLP(64,32)':  (64, 32),
    'MLP(128,64)': (128, 64),
}

ablation_results = []
for name, arch in architectures.items():
    m = MLPClassifier(
        hidden_layer_sizes=arch,
        activation=best_params['activation'],
        alpha=best_params['alpha'],
        learning_rate_init=best_params['learning_rate_init'],
        solver='adam', max_iter=500,
        early_stopping=True, validation_fraction=0.1,
        random_state=RANDOM_SEED
    )
    scores = cross_val_score(m, X_all_sel, y,
                             cv=StratifiedKFold(5, shuffle=True,
                                                random_state=RANDOM_SEED),
                             scoring='f1_weighted', n_jobs=-1)
    ablation_results.append({'Architecture': name,
                              'Mean F1': scores.mean(),
                              'Std F1': scores.std()})
    print(f"  {name:15s} → F1 = {scores.mean():.4f} ± {scores.std():.4f}")

ablation_df = pd.DataFrame(ablation_results)
ablation_df.to_csv(f'{OUTPUT_DIR}/ablation_results.csv', index=False)

# ── Plot 8: Ablation Study Bar Chart ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(ablation_df['Architecture'], ablation_df['Mean F1'],
       yerr=ablation_df['Std F1'], capsize=5,
       color='#5C85D6', edgecolor='black')
ax.set_title('Architecture Ablation Study (5-Fold CV F1-weighted)', fontsize=12)
ax.set_xlabel('ANN Architecture')
ax.set_ylabel('Mean F1-weighted Score')
ax.set_ylim(ablation_df['Mean F1'].min() - 0.05, 1.0)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig8_ablation_study.png', dpi=150)
plt.close()
print(f"[SAVED] fig8_ablation_study.png")

# ─────────────────────────────────────────────────────────────────────────────
# 9. SAVE METRICS SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
metrics_summary = {
    'best_params'         : str(best_params),
    'cv_mean_accuracy'    : round(cv_acc.mean(), 4),
    'cv_std_accuracy'     : round(cv_acc.std(), 4),
    'cv_mean_f1_weighted' : round(cv_f1.mean(), 4),
    'cv_std_f1_weighted'  : round(cv_f1.std(), 4),
    'test_accuracy'       : round(test_acc, 4),
    'test_f1_weighted'    : round(test_f1, 4),
    'test_f1_macro'       : round(test_f1_macro, 4),
    'n_features_selected' : len(selected_features),
    'selected_features'   : str(selected_features),
    'n_iterations'        : final_mlp.n_iter_,
}

metrics_df = pd.DataFrame([metrics_summary])
metrics_df.to_csv(f'{OUTPUT_DIR}/metrics_summary.csv', index=False)

print("\n" + "=" * 60)
print("ALL STEPS COMPLETED SUCCESSFULLY")
print("=" * 60)
print(f"\n[SUMMARY]")
print(f"  Best Architecture : {best_params['hidden_layer_sizes']}")
print(f"  Activation        : {best_params['activation']}")
print(f"  L2 Alpha          : {best_params['alpha']}")
print(f"  Learning Rate     : {best_params['learning_rate_init']}")
print(f"  CV Accuracy       : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
print(f"  CV F1 (weighted)  : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
print(f"  Test Accuracy     : {test_acc:.4f}")
print(f"  Test F1 (weighted): {test_f1:.4f}")
print(f"\n  All figures saved to: {OUTPUT_DIR}/")
print("=" * 60)
