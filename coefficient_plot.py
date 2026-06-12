import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv('https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv', 
                 names=columns)

# 数据清洗
features_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df.copy()
for feature in features_with_zeros:
    median_val = df_clean[df_clean[feature] != 0][feature].median()
    df_clean[feature] = df_clean[feature].replace(0, median_val)

X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

# 标准化和训练
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, 
                                                     random_state=42, stratify=y)

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)

# 提取系数
coefficients = lr.coef_[0]
feature_names = X.columns
or_values = np.exp(coefficients)

# 创建DataFrame
coef_df = pd.DataFrame({
    '特征': feature_names,
    '系数': coefficients,
    '比值比(OR)': or_values
})
coef_df = coef_df.sort_values('系数')

# 绘图
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：特征系数
colors_coef = ['#e74c3c' if c > 0 else '#2ecc71' for c in coef_df['系数']]
axes[0].barh(coef_df['特征'], coef_df['系数'], color=colors_coef, edgecolor='black')
axes[0].axvline(x=0, color='black', linestyle='-', linewidth=0.8)
axes[0].set_xlabel('回归系数值', fontsize=12)
axes[0].set_title('逻辑回归特征系数', fontsize=12)

# 添加数值标签
for i, (v, coef) in enumerate(zip(coef_df['特征'], coef_df['系数'])):
    axes[0].text(coef + 0.02 if coef >= 0 else coef - 0.15, i, f'{coef:.4f}', 
                va='center', fontsize=9)

# 右图：比值比（对数尺度）
colors_or = ['#e74c3c' if or_val > 1 else '#2ecc71' for or_val in coef_df['比值比(OR)']]
bars = axes[1].barh(coef_df['特征'], coef_df['比值比(OR)'], color=colors_or, edgecolor='black')
axes[1].axvline(x=1, color='black', linestyle='-', linewidth=0.8, label='基准线 (OR=1)')
axes[1].set_xlabel('比值比 (Odds Ratio)', fontsize=12)
axes[1].set_title('比值比分析（对数尺度）', fontsize=12)

# 设置对数尺度
axes[1].set_xscale('log')
axes[1].set_xlim(0.8, 1.5)

for i, (feature, or_val) in enumerate(zip(coef_df['特征'], coef_df['比值比(OR)'])):
    axes[1].text(or_val + 0.02, i, f'{or_val:.4f}', va='center', fontsize=9)

axes[1].legend(loc='lower right')

plt.suptitle('逻辑回归模型解释性分析', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figure5_coefficients.png', dpi=300, bbox_inches='tight')
plt.close()
print('figure5_coefficients.png 已保存')

print("\n特征系数分析结果:")
print(coef_df.round(4))