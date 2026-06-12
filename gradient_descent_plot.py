import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def f(x):
    return x**4 - 4*x**2 + 2

def f_prime(x):
    return 4*x**3 - 8*x

x = np.linspace(-2.5, 2.5, 400)
y = f(x)

learning_rate = 0.08
max_iters = 20
initial_x = 1.8

x_vals = [initial_x]
y_vals = [f(initial_x)]

x_current = initial_x
for i in range(max_iters):
    gradient = f_prime(x_current)
    x_current = x_current - learning_rate * gradient
    x_vals.append(x_current)
    y_vals.append(f(x_current))

plt.figure(figsize=(10, 6))
plt.plot(x, y, linewidth=2, label='目标函数 f(x)')
plt.scatter(x_vals, y_vals, c='red', s=50, zorder=5, 
            label='梯度下降迭代点', edgecolors='darkred', linewidth=1.5)
plt.plot(x_vals, y_vals, 'r--', alpha=0.5, linewidth=1)

for i, (x_i, y_i) in enumerate(zip(x_vals, y_vals)):
    plt.annotate(f'{i}', (x_i, y_i), textcoords="offset points", 
                xytext=(8, 5), ha='center', fontsize=9)

plt.xlabel('参数值 x', fontsize=12)
plt.ylabel('函数值 f(x)', fontsize=12)
plt.title('梯度下降法迭代过程示意图', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('figure2_gradient_descent.png', dpi=300, bbox_inches='tight')
plt.close()
print('figure2_gradient_descent.png 已保存')