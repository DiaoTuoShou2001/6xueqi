#!/usr/bin/env python3

"""

优化方法:弦截法、牛顿法、Marquardt法 (通用函数版)

Вариант 2

"""

import math

import numpy as np

import matplotlib.pyplot as plt

# ==================== 1. 定义测试函数包 ====================

# 将函数和导数打包,方便切换

FUNCTION_SETS = {

    'variant_2': {

        'name': 'Вариант 2: $x^4 + x^2 + x + 1$',

        'func': lambda x: x**4 + x**2 + x + 1,

        'df': lambda x: 4*x**3 + 2*x + 1,

        'd2f': lambda x: 12*x**2 + 2,

        'interval': [-1, 0],

        'x_range': [-2, 1]

    },

    'new_function': {

        'name': 'Новая функция: $x \cdot \arctan(x) - 0.5 \cdot \ln(1+x^2)$',

        'func': lambda x: x * math.atan(x) - 0.5 * math.log(1 + x**2),

        'df': lambda x: math.atan(x),

        'd2f': lambda x: 1.0 / (1 + x**2),

        'interval': [-1.5, 1.5], # 通用区间

        'x_range': [-2, 2]

    }

}

# ==================== 2. 通用优化算法 (核心优化) ====================

# 现在这些函数接收 f, df, d2f 作为参数,完全独立于具体数学公式

def secant_method(func, df, x0, x1, epsilon, max_iter=100):

    """

    通用弦截法:寻找 f'(x) = 0 的根

    """

    history = [(x0, func(x0)), (x1, func(x1))]

    func_calls = 2 # 初始计算

    

    for i in range(max_iter):

        if abs(x1 - x0) < epsilon:

            break

            

        f0, f1 = df(x0), df(x1) # 计算一阶导数

        func_calls += 2

        

        # 防止除零

        if abs(f1 - f0) < 1e-15:

            break

            

        x_new = x1 - f1 * (x1 - x0) / (f1 - f0)

        x0, x1 = x1, x_new

        history.append((x1, func(x1)))

        func_calls += 1 # 计算新点的函数值

        

    return x1, func(x1), history, func_calls

def newton_method(func, df, d2f, x0, epsilon, max_iter=100):

    """

    通用牛顿法

    """

    history = [(x0, func(x0))]

    func_calls = 1

    x = x0

    

    for i in range(max_iter):

        f1, f2 = df(x), d2f(x)

        func_calls += 2 # 计算一阶和二阶导数

        

        if abs(f1) < epsilon:

            break

            

        if abs(f2) < 1e-15:

            print(f"  [牛顿] 警告: f''(x) ≈ 0")

            break

            

        x = x - f1 / f2

        history.append((x, func(x)))

        func_calls += 1

        

    return x, func(x), history, func_calls

def marquardt_method(func, df, d2f, x0, epsilon, max_iter=100, lambda_init=1.0):

    """

    通用马夸特法

    """

    history = [(x0, func(x0))]

    func_calls = 1

    x = x0

    lam = lambda_init

    

    for i in range(max_iter):

        f1, f2 = df(x), d2f(x)

        func_calls += 2

        

        if abs(f1) < epsilon:

            break

            

        # 阻尼牛顿步长

        delta = -f1 / (f2 + lam)

        x_new = x + delta

        

        # 检查是否改进

        f_current = func(x)

        f_next = func(x_new)

        func_calls += 1

        

        if f_next < f_current:

            x = x_new

            lam = lam / 2

            history.append((x, f_next))

        else:

            lam = lam * 2

            if lam > 1e10: # 发散保护

                break

                

    return x, func(x), history, func_calls

# ==================== 3. 通用绘图与分析 ====================

def run_experiment(problem_name, func_set, epsilons):

    """

    通用实验运行器

    """

    print("\n" + "="*60)

    print(f"ЗАПУСК ЭКСПЕРИМЕНТА: {func_set['name']}")

    print("="*60)

    

    results = []

    A, B = func_set['interval']

    

    for eps in epsilons:

        print(f"\n--- Точность ε = {eps:.0e} ---")

        

        # 1. 弦截法 (需要两个点)

        x0_sec, x1_sec = A + 0.2, B - 0.2

        x_sec, f_sec, hist_sec, calls_sec = secant_method(

            func_set['func'], func_set['df'], x0_sec, x1_sec, eps

        )

        print(f"  Secant: x={x_sec:.6f} (Итераций: {len(hist_sec)-1}, Вычислений: {calls_sec})")

        # 2. 牛顿法

        x0_newt = (A + B) / 2

        x_newt, f_newt, hist_newt, calls_newt = newton_method(

            func_set['func'], func_set['df'], func_set['d2f'], x0_newt, eps

        )

        print(f"  Newton: x={x_newt:.6f} (Итераций: {len(hist_newt)-1}, Вычислений: {calls_newt})")

        # 3. Marquardt法

        x0_marq = (A + B) / 2

        x_marq, f_marq, hist_marq, calls_marq = marquardt_method(

            func_set['func'], func_set['df'], func_set['d2f'], x0_marq, eps

        )

        print(f"  Marquardt: x={x_marq:.6f} (Итераций: {len(hist_marq)-1}, Вычислений: {calls_marq})")

        results.append({

            'epsilon': eps,

            'secant': (x_sec, f_sec, hist_sec, calls_sec),

            'newton': (x_newt, f_newt, hist_newt, calls_newt),

            'marquardt': (x_marq, f_marq, hist_marq, calls_marq)

        })

    # 绘制收敛轨迹图

    final_result = results[-1]

    plot_convergence(

        func_set['func'], func_set['x_range'],

        final_result['secant'][2],

        final_result['newton'][2], 

        final_result['marquardt'][2],

        func_set['name'] + " (Convergence)"

    )

    

    # 绘制计算次数对比图

    plot_func_calls(results, func_set['name'])

    

    return results

def plot_convergence(func, x_range, hist_sec, hist_newt, hist_marq, title):

    """

    通用收敛图绘制

    """

    x_vals = np.linspace(x_range[0], x_range[1], 1000)

    y_vals = [func(x) for x in x_vals]

    

    plt.figure(figsize=(12, 8))

    plt.plot(x_vals, y_vals, 'b-', label='f(x)', linewidth=2, alpha=0.5)

    

    # 绘制轨迹点

    plt.plot([h[0] for h in hist_sec], [h[1] for h in hist_sec], 'o-', label='Secant', markersize=4)

    plt.plot([h[0] for h in hist_newt], [h[1] for h in hist_newt], 's-', label='Newton', markersize=4)

    plt.plot([h[0] for h in hist_marq], [h[1] for h in hist_marq], '^-', label='Marquardt', markersize=4)

    

    plt.title(title)

    plt.xlabel('x')

    plt.ylabel('f(x)')

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.savefig(f'convergence_{hash(title)}.png')

    plt.close()

def plot_func_calls(results, func_name):

    """

    绘制计算次数对比图

    """

    # 提取数据

    epsilons = [r['epsilon'] for r in results]

    calls_sec = [r['secant'][3] for r in results]

    calls_newt = [r['newton'][3] for r in results]

    calls_marq = [r['marquardt'][3] for r in results]

    

    # 创建图表

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    

    # 左图: 线性坐标

    ax1 = axes[0]

    x_pos = np.arange(len(epsilons))

    width = 0.25

    

    bars1 = ax1.bar(x_pos - width, calls_sec, width, label='Secant', color='#3498db', alpha=0.8)

    bars2 = ax1.bar(x_pos, calls_newt, width, label='Newton', color='#e74c3c', alpha=0.8)

    bars3 = ax1.bar(x_pos + width, calls_marq, width, label='Marquardt', color='#2ecc71', alpha=0.8)

    

    ax1.set_xlabel('Точность ε', fontsize=12)

    ax1.set_ylabel('Количество вычислений', fontsize=12)

    ax1.set_title(f'{func_name}\nСравнение вычислительных затрат', fontsize=12)

    ax1.set_xticks(x_pos)

    ax1.set_xticklabels([f'{e:.0e}' for e in epsilons])

    ax1.legend()

    ax1.grid(True, axis='y', alpha=0.3)

    

    # 在柱子上显示数值

    for bars in [bars1, bars2, bars3]:

        for bar in bars:

            height = bar.get_height()

            ax1.annotate(f'{int(height)}',

                        xy=(bar.get_x() + bar.get_width() / 2, height),

                        xytext=(0, 3),

                        textcoords="offset points",

                        ha='center', va='bottom', fontsize=8)

    

    # 右图: 对数坐标

    ax2 = axes[1]

    ax2.semilogy(epsilons, calls_sec, 'o-', label='Secant', color='#3498db', linewidth=2, markersize=8)

    ax2.semilogy(epsilons, calls_newt, 's-', label='Newton', color='#e74c3c', linewidth=2, markersize=8)

    ax2.semilogy(epsilons, calls_marq, '^-', label='Marquardt', color='#2ecc71', linewidth=2, markersize=8)

    

    ax2.set_xlabel('Точность ε', fontsize=12)

    ax2.set_ylabel('Количество вычислений (log)', fontsize=12)

    ax2.set_title(f'{func_name}\nЗависимость от точности', fontsize=12)

    ax2.legend()

    ax2.grid(True, alpha=0.3)

    ax2.invert_xaxis()  # 精度从低到高显示

    

    # 调整布局并保存

    plt.tight_layout()

    filename = f'func_calls_{hash(func_name)}.png'

    plt.savefig(filename, dpi=150, bbox_inches='tight')

    plt.close()

    print(f"\n[图表已保存] {filename}")

# ==================== 4. 主程序 ====================

def main():

    EPSILONS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]

    

    # 现在只需要循环调用,无需复制粘贴代码块

    for problem_name, func_set in FUNCTION_SETS.items():

        run_experiment(problem_name, func_set, EPSILONS)

if __name__ == "__main__":

    main()
