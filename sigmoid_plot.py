"Sigmoid函数曲线图生成"

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-10, 10, 500)
s = sigmoid(z)

plt.figure(figsize=(8, 5))
plt.plot(z, s, linewidth=2.5, color='#1f77b4')
plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='阈值 = 0.5')
plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
plt.xlim(-7, 7)
plt.ylim(-0.05, 1.05)
plt.xlabel('线性输出值 z', fontsize=12)
plt.ylabel('概率值 σ(z)', fontsize=12)
plt.title('Sigmoid函数曲线', fontsize=14)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('figure1_sigmoid.png', dpi=300, bbox_inches='tight')
plt.close()
print('figure1_sigmoid.png 已保存')