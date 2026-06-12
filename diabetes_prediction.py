"""
糖尿病发病风险预测——逻辑回归模型
基于 Pima Indians Diabetes Database
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("糖尿病发病风险预测模型")
print("=" * 60)

# ==================== 1. 数据加载 ====================
print("\n[1] 加载数据...")
# 请将数据集放置于相同目录下
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv(url, names=columns)

print(f"数据集形状: {df.shape}")
print(f"数据集前5行:\n{df.head()}")
print(f"\n数据集统计信息:\n{df.describe()}")

# ==================== 2. 数据探索 ====================
print("\n[2] 数据探索与分析...")

# 2.1 目标变量分布
print(f"\n目标变量分布:\n{df['Outcome'].value_counts()}")
print(f"患病比例: {df['Outcome'].mean():.2%}")

# 2.2 特征中的0值分析
print("\n各特征中0值的统计:")
zero_counts = {}
features_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for feature in features_with_zeros:
    zero_count = (df[feature] == 0).sum()
    zero_pct = zero_count / len(df) * 100
    zero_counts[feature] = {'count': zero_count, 'pct': zero_pct}
    print(f"  {feature}: {zero_count} 个0值 ({zero_pct:.2f}%)")

# ==================== 3. 数据预处理 ====================
print("\n[3] 数据预处理...")

# 3.1 创建数据副本
df_clean = df.copy()

# 3.2 用中位数填充不合理0值
for feature in features_with_zeros:
    median_val = df_clean[df_clean[feature] != 0][feature].median()
    df_clean[feature] = df_clean[feature].replace(0, median_val)
    print(f"  {feature}: 用中位数 {median_val:.2f} 填充")

# 3.3 分割特征和目标变量
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

# 3.4 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

# 3.5 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\n训练集样本数: {len(X_train)}")
print(f"测试集样本数: {len(X_test)}")

# ==================== 4. 模型训练与评估 ====================
print("\n[4] 模型训练与评估...")

results = {}
trained_models = {}

# 4.1 逻辑回归模型
print("\n4.1 逻辑回归模型...")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
y_pred_proba_lr = lr.predict_proba(X_test)[:, 1]

results['Logistic Regression'] = {
    'Accuracy': accuracy_score(y_test, y_pred_lr),
    'Precision': precision_score(y_test, y_pred_lr),
    'Recall': recall_score(y_test, y_pred_lr),
    'F1': f1_score(y_test, y_pred_lr),
    'AUC': roc_auc_score(y_test, y_pred_proba_lr)
}
trained_models['LR'] = lr
print(f"  准确率: {results['Logistic Regression']['Accuracy']:.4f}")
print(f"  AUC: {results['Logistic Regression']['AUC']:.4f}")

# 4.2 随机森林模型
print("\n4.2 随机森林模型...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_pred_proba_rf = rf.predict_proba(X_test)[:, 1]

results['Random Forest'] = {
    'Accuracy': accuracy_score(y_test, y_pred_rf),
    'Precision': precision_score(y_test, y_pred_rf),
    'Recall': recall_score(y_test, y_pred_rf),
    'F1': f1_score(y_test, y_pred_rf),
    'AUC': roc_auc_score(y_test, y_pred_proba_rf)
}
trained_models['RF'] = rf
print(f"  准确率: {results['Random Forest']['Accuracy']:.4f}")
print(f"  AUC: {results['Random Forest']['AUC']:.4f}")

# 4.3 XGBoost模型
print("\n4.3 XGBoost模型...")
xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
y_pred_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

results['XGBoost'] = {
    'Accuracy': accuracy_score(y_test, y_pred_xgb),
    'Precision': precision_score(y_test, y_pred_xgb),
    'Recall': recall_score(y_test, y_pred_xgb),
    'F1': f1_score(y_test, y_pred_xgb),
    'AUC': roc_auc_score(y_test, y_pred_proba_xgb)
}
trained_models['XGB'] = xgb_model
print(f"  准确率: {results['XGBoost']['Accuracy']:.4f}")
print(f"  AUC: {results['XGBoost']['AUC']:.4f}")

# ==================== 5. 结果汇总 ====================
print("\n[5] 模型性能汇总")
print("=" * 60)
results_df = pd.DataFrame(results).T
print(results_df.round(4))

# ==================== 6. 逻辑回归系数分析 ====================
print("\n[6] 逻辑回归系数分析")
coefficients = pd.DataFrame({
    '特征': X.columns,
    '系数': lr.coef_[0],
    '比值比(OR)': np.exp(lr.coef_[0])
})
coefficients = coefficients.sort_values('系数', ascending=False)
print(coefficients.round(4))

# ==================== 7. 交叉验证 ====================
print("\n[7] 5折交叉验证")
cv_scores_lr = cross_val_score(lr, X_scaled, y, cv=5, scoring='accuracy')
cv_scores_rf = cross_val_score(rf, X_scaled, y, cv=5, scoring='accuracy')
cv_scores_xgb = cross_val_score(xgb_model, X_scaled, y, cv=5, scoring='accuracy')
print(f"逻辑回归 CV准确率: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std() * 2:.4f})")
print(f"随机森林 CV准确率: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std() * 2:.4f})")
print(f"XGBoost CV准确率: {cv_scores_xgb.mean():.4f} (+/- {cv_scores_xgb.std() * 2:.4f})")

print("\n" + "=" * 60)
print("模型训练完成！")
print("=" * 60)