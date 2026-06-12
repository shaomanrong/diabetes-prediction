import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
df = pd.read_csv('https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv', 
                 names=columns)

outcome_counts = df['Outcome'].value_counts()
labels = ['未患病 (0)', '患病 (1)']
colors = ['#2ecc71', '#e74c3c']

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].pie(outcome_counts.values, labels=labels, autopct='%1.1f%%', 
            colors=colors, startangle=90, explode=(0, 0.05))
axes[0].set_title('目标变量类别分布（饼图）', fontsize=12)

bars = axes[1].bar(labels, outcome_counts.values, color=colors, edgecolor='black')
axes[1].set_title('目标变量类别分布（柱状图）', fontsize=12)
axes[1].set_xlabel('类别', fontsize=11)
axes[1].set_ylabel('样本数量', fontsize=11)

for bar, count in zip(bars, outcome_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                f'n={count}', ha='center', va='bottom', fontsize=11)

plt.suptitle('数据集中糖尿病患病情况分布', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figure3_class_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print('figure3_class_distribution.png 已保存')

print(f"未患病样本数: {outcome_counts[0]}, 比例: {outcome_counts[0]/len(df):.1%}")
print(f"患病样本数: {outcome_counts[1]}, 比例: {outcome_counts[1]/len(df):.1%}")
print(f"不平衡比例: {outcome_counts[0]/outcome_counts[1]:.2f}:1")