"""
实验作业3：一维最小化方法
变体2：
  - 逐位搜索法（p - 初始区间分割数，q - 步长缩减系数）
  - 黄金分割法
  - 折线法（牛顿法）

问题1：f(x) = x^4 + x^2 + x + 1, x ∈ [-1, 0], ε = 10^-2
问题2：f(x) = e^x - 1 - x - x^2/2 - x^3/6, x ∈ [-5, 5], ε = 10^-4
问题3：f_sin(x) = x/10 + 2*sin(4x), x ∈ [0, 4] - 最小化任务
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, List


# ============================================
# 目标函数
# ============================================

def f(x):
    """
    问题1：f(x) = x^4 + x^2 + x + 1
    区间：x ∈ [-1, 0]
    """
    return x**4 + x**2 + x + 1


def f_exp(x):
    """
    问题2：f(x) = e^x - 1 - x - x^2/2 - x^3/6
    区间：x ∈ [-5, 5]
    
    这是e^x泰勒展开到3阶的余项：
    e^x ≈ 1 + x + x^2/2 + x^3/6 + ... 
    f(x) = e^x - (1 + x + x^2/2 + x^3/6) = x^4/24 + x^5/120 + ...
    
    特点：x = 0 是4阶平坦极小值点
    """
    return np.exp(x) - 1 - x - x**2/2 - x**3/6


def f_sin(x):
    """
    问题3：f_sin(x) = x/10 + 2*sin(4x)
    区间：x ∈ [0, 4]
    """
    return x/10 + 2*np.sin(4*x)


# ============================================
# 1. 逐位搜索法（带参数p和q）
# ============================================

def bitwise_search_method(f: Callable, a: float, b: float, 
                          p: int = 10, q: float = 0.5, 
                          eps: float = 1e-6, max_iter: int = 10000) -> Tuple[float, float, int, List]:
    """
    逐位搜索法（带参数p和q）
    """
    n_calls = 0
    history = []
    
    h = (b - a) / p
    iteration = 0
    
    while abs(b - a) > eps and iteration < max_iter:
        iteration += 1
        
        x_points = [a + i * h for i in range(p + 1)]
        
        f_values = []
        for x in x_points:
            x_clamped = max(a, min(b, x))
            fx = f(x_clamped)
            n_calls += 1
            f_values.append(fx)
            history.append((x_clamped, fx))
        
        min_idx = np.argmin(f_values)
        x_min = x_points[min_idx]
        
        if min_idx == 0:
            a, b = x_points[0], x_points[1]
        elif min_idx == len(x_points) - 1:
            a, b = x_points[-2], x_points[-1]
        else:
            a, b = x_points[min_idx - 1], x_points[min_idx + 1]
        
        h = (b - a) / p
        
        if h < 1e-15:
            break
    
    x_final = (a + b) / 2
    f_final = f(x_final)
    n_calls += 1
    history.append((x_final, f_final))
    
    return x_final, f_final, n_calls, history


# ============================================
# 2. 黄金分割法
# ============================================

def golden_section_method(f: Callable, a: float, b: float, 
                          eps: float = 1e-6, max_iter: int = 1000) -> Tuple[float, float, int, List]:
    """
    黄金分割法
    """
    n_calls = 0
    history = []
    
    gr = (np.sqrt(5) - 1.0) / 2.0
    
    x1 = a + (1 - gr) * (b - a)
    x2 = a + gr * (b - a)
    
    f1, f2 = f(x1), f(x2)
    n_calls += 2
    history.extend([(x1, f1), (x2, f2)])
    
    iteration = 0
    while abs(b - a) > eps and iteration < max_iter:
        iteration += 1
        
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = a + (1 - gr) * (b - a)
            f1 = f(x1)
            n_calls += 1
            history.append((x1, f1))
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + gr * (b - a)
            f2 = f(x2)
            n_calls += 1
            history.append((x2, f2))
    
    x_min = (a + b) / 2
    f_min = f(x_min)
    n_calls += 1
    history.append((x_min, f_min))
    
    return x_min, f_min, n_calls, history


# ============================================
# 3. 折线法（牛顿法）
# ============================================

def broken_line_method(f: Callable, a: float, b: float, 
                       eps: float = 1e-6, max_iter: int = 1000,
                       h_deriv: float = 1e-7, x0: float = None) -> Tuple[float, float, int, List]:
    """
    折线法（带数值导数的牛顿法）
    
    参数:
        f: 目标函数
        a, b: 初始区间
        eps: 所需精度
        max_iter: 最大迭代次数
        h_deriv: 数值微分步长
        x0: 初始点（可选，默认为区间中点）
    """
    n_calls = 0
    history = []
    
    def compute_derivatives(x):
        nonlocal n_calls
        fx_plus, fx_minus = f(x + h_deriv), f(x - h_deriv)
        fx = f(x)
        n_calls += 3
        df = (fx_plus - fx_minus) / (2 * h_deriv)
        d2f = (fx_plus - 2 * fx + fx_minus) / (h_deriv ** 2)
        return df, d2f
    
    # 使用指定的初始点或区间中点
    x = x0 if x0 is not None else (a + b) / 2
    fx = f(x)
    n_calls += 1
    history.append((x, fx))
    
    for iteration in range(max_iter):
        dfx, d2fx = compute_derivatives(x)
        
        if abs(dfx) < eps:
            # 梯度已经接近0，找到极值点
            break
        
        if d2fx > 0:
            # 二阶导数为正，使用牛顿迭代（向极小值点收敛）
            x_new = x - dfx / d2fx
        else:
            # 二阶导数非正，函数在该点非凸（可能是极大值点或拐点）
            # 使用梯度下降法，但限制步长
            if dfx > 0:
                # 梯度为正，向左搜索
                step = min(0.1, (x - a) / 2) if x > a else 0
                x_new = x - step if step > 0 else x
            else:
                # 梯度为负，向右搜索
                step = min(0.1, (b - x) / 2) if x < b else 0
                x_new = x + step if step > 0 else x
        
        # 边界处理：如果牛顿迭代超出边界，使用二分步长
        if x_new < a:
            x_new = (x + a) / 2
        elif x_new > b:
            x_new = (x + b) / 2
        
        # 如果步长太小，尝试在梯度方向上进行线搜索
        if abs(x_new - x) < eps * 0.1:
            if dfx > 0:
                x_new = max(a, x - 0.01)
            else:
                x_new = min(b, x + 0.01)
        
        fx_new = f(x_new)
        n_calls += 1
        history.append((x_new, fx_new))
        
        if abs(x_new - x) < eps:
            break
        
        x, fx = x_new, fx_new
    
    return x, fx, n_calls, history


# ============================================
# 问题3：f_sin 最小化任务 - 改进版本
# ============================================

def multi_start_optimization(f: Callable, a: float, b: float, 
                              method: Callable, eps: float = 1e-6,
                              n_starts: int = 5) -> Tuple[float, float, int, List, List]:
    """
    多初始点优化：从多个不同的初始点开始优化，返回最好的结果
    
    参数:
        f: 目标函数
        a, b: 区间边界
        method: 优化方法函数
        eps: 精度
        n_starts: 初始点数量
    
    返回:
        x_best: 最优解
        f_best: 最优函数值
        total_calls: 总函数调用次数
        all_results: 所有初始点的结果列表
        best_history: 最优解的迭代历史
    """
    # 均匀分布的初始点
    initial_points = np.linspace(a + 0.1, b - 0.1, n_starts)
    
    all_results = []
    best_f = float('inf')
    best_result = None
    total_calls = 0
    
    print(f"\n{'='*80}")
    print("МУЛЬТИСТАРТ ОПТИМИЗАЦИЯ (Multi-Start Optimization)")
    print(f"{'='*80}")
    print(f"Количество начальных точек: {n_starts}")
    print(f"\n{'Начальная точка':<18} {'Результат x':<15} {'f(x)':<15} {'Вызовы':<10} {'Тип':<15}")
    print("-" * 75)
    
    for i, x0 in enumerate(initial_points):
        # 为每个初始点创建小区间
        a_local = max(a, x0 - 0.5)
        b_local = min(b, x0 + 0.5)
        
        x_res, f_res, n_calls, history = method(f, a_local, b_local, eps=eps, x0=x0)
        total_calls += n_calls
        
        # 判断极值点类型
        _, d2f = compute_derivatives_numerical(f, x_res)
        if d2f > 0:
            ext_type = "минимум"
        elif d2f < 0:
            ext_type = "максимум"
        else:
            ext_type = "седловая"
        
        result = {
            'initial': x0,
            'x': x_res,
            'f': f_res,
            'calls': n_calls,
            'type': ext_type,
            'history': history
        }
        all_results.append(result)
        
        print(f"{x0:<18.6f} {x_res:<15.6f} {f_res:<15.6f} {n_calls:<10} {ext_type:<15}")
        
        # 更新最优解（寻找最小值）
        if f_res < best_f:
            best_f = f_res
            best_result = result
    
    print("-" * 75)
    print(f"\nЛУЧШИЙ РЕЗУЛЬТАТ:")
    print(f"   x_best = {best_result['x']:.8f}")
    print(f"   f(x_best) = {best_result['f']:.12f}")
    print(f"   Начальная точка: {best_result['initial']:.6f}")
    print(f"   Общее количество вызовов функции: {total_calls}")
    
    return best_result['x'], best_result['f'], total_calls, all_results, best_result['history']


def random_start_optimization(f: Callable, a: float, b: float, 
                               method: Callable, eps: float = 1e-6,
                               n_random: int = 10, seed: int = 42) -> Tuple[float, float, int, List, List]:
    """
    随机初始点优化：随机选择初始点进行优化
    
    参数:
        f: 目标函数
        a, b: 区间边界
        method: 优化方法函数
        eps: 精度
        n_random: 随机初始点数量
        seed: 随机种子
    
    返回:
        x_best: 最优解
        f_best: 最优函数值
        total_calls: 总函数调用次数
        all_results: 所有结果列表
        best_history: 最优解的迭代历史
    """
    np.random.seed(seed)
    initial_points = np.random.uniform(a + 0.05, b - 0.05, n_random)
    
    all_results = []
    best_f = float('inf')
    best_result = None
    total_calls = 0
    
    print(f"\n{'='*80}")
    print("СЛУЧАЙНАЯ ИНИЦИАЛИЗАЦИЯ (Random Start Optimization)")
    print(f"{'='*80}")
    print(f"Количество случайных точек: {n_random}")
    print(f"Seed: {seed}")
    print(f"\n{'Начальная точка':<18} {'Результат x':<15} {'f(x)':<15} {'Вызовы':<10} {'Тип':<15}")
    print("-" * 75)
    
    for i, x0 in enumerate(initial_points):
        # 为每个初始点创建小区间
        a_local = max(a, x0 - 0.3)
        b_local = min(b, x0 + 0.3)
        
        x_res, f_res, n_calls, history = method(f, a_local, b_local, eps=eps, x0=x0)
        total_calls += n_calls
        
        # 判断极值点类型
        _, d2f = compute_derivatives_numerical(f, x_res)
        if d2f > 0:
            ext_type = "минимум"
        elif d2f < 0:
            ext_type = "максимум"
        else:
            ext_type = "седловая"
        
        result = {
            'initial': x0,
            'x': x_res,
            'f': f_res,
            'calls': n_calls,
            'type': ext_type,
            'history': history
        }
        all_results.append(result)
        
        marker = " ***" if f_res < best_f else ""
        print(f"{x0:<18.6f} {x_res:<15.6f} {f_res:<15.6f} {n_calls:<10} {ext_type:<15}{marker}")
        
        # 更新最优解
        if f_res < best_f:
            best_f = f_res
            best_result = result
    
    print("-" * 75)
    print(f"\nЛУЧШИЙ РЕЗУЛЬТАТ:")
    print(f"   x_best = {best_result['x']:.8f}")
    print(f"   f(x_best) = {best_result['f']:.12f}")
    print(f"   Начальная точка: {best_result['initial']:.6f}")
    print(f"   Общее количество вызовов функции: {total_calls}")
    
    return best_result['x'], best_result['f'], total_calls, all_results, best_result['history']


def compute_derivatives_numerical(f: Callable, x: float, h: float = 1e-7) -> Tuple[float, float]:
    """计算数值导数"""
    fx_plus = f(x + h)
    fx_minus = f(x - h)
    fx = f(x)
    df = (fx_plus - fx_minus) / (2 * h)
    d2f = (fx_plus - 2 * fx + fx_minus) / (h ** 2)
    return df, d2f


def hybrid_optimization(f: Callable, a: float, b: float, eps: float = 1e-6) -> Tuple[float, float, int, List]:
    """
    混合优化方法：先用黄金分割法全局搜索定位大致区域，
    再用折线法（牛顿法）进行局部精炼
    
    参数:
        f: 目标函数
        a, b: 区间边界
        eps: 精度
    
    返回:
        x_best: 最优解
        f_best: 最优函数值
        total_calls: 总函数调用次数
        history: 迭代历史
    """
    print(f"\n{'='*80}")
    print("ГИБРИДНЫЙ МЕТОД (Hybrid: Golden Section + Newton)")
    print(f"{'='*80}")
    
    # 第一阶段：黄金分割法全局搜索（粗精度）
    print("\n[Этап 1] Глобальный поиск методом золотого сечения...")
    coarse_eps = (b - a) * 0.05  # 粗精度：缩小到原区间的5%
    x_coarse, f_coarse, n_calls_gs, history_gs = golden_section_method(f, a, b, eps=coarse_eps)
    print(f"   Грубое приближение: x = {x_coarse:.6f}, f(x) = {f_coarse:.6f}")
    print(f"   Вызовов функции: {n_calls_gs}")
    
    # 第二阶段：在找到的点附近创建小区间，用折线法精炼
    print("\n[Этап 2] Локальное уточнение методом Ньютона...")
    delta = (b - a) * 0.1  # 小区间半径为原区间的10%
    a_local = max(a, x_coarse - delta)
    b_local = min(b, x_coarse + delta)
    
    x_refined, f_refined, n_calls_bl, history_bl = broken_line_method(f, a_local, b_local, eps=eps, x0=x_coarse)
    print(f"   Уточненное решение: x = {x_refined:.8f}, f(x) = {f_refined:.12f}")
    print(f"   Вызовов функции: {n_calls_bl}")
    
    # 合并历史记录
    total_history = history_gs + history_bl
    total_calls = n_calls_gs + n_calls_bl
    
    print(f"\nИТОГО:")
    print(f"   x_best = {x_refined:.8f}")
    print(f"   f(x_best) = {f_refined:.12f}")
    print(f"   Общее количество вызовов функции: {total_calls}")
    
    # 验证
    df, d2f = compute_derivatives_numerical(f, x_refined)
    print(f"   Проверка: f'({x_refined:.6f}) = {df:.6e}")
    print(f"   Проверка: f''({x_refined:.6f}) = {d2f:.6f}")
    
    return x_refined, f_refined, total_calls, total_history


def run_f_sin_optimization():
    """
    使用多种方法最小化 f_sin(x) = x/10 + 2*sin(4x)
    包括：多初始点、随机初始点、混合方法
    """
    
    a, b = 0.0, 4.0
    eps = 1e-6
    
    print("=" * 80)
    print("ЗАДАЧА 3: МИНИМИЗАЦИЯ f_sin(x) = x/10 + 2*sin(4x)")
    print("=" * 80)
    print(f"\nФункция: f_sin(x) = x/10 + 2*sin(4x)")
    print(f"Интервал: x ∈ [{a}, {b}]")
    print(f"Точность: ε = {eps}")
    print()
    
    # 解析分析
    print("=" * 80)
    print("АНАЛИТИЧЕСКОЕ РЕШЕНИЕ")
    print("=" * 80)
    print("""
Производные:
    f'(x) = 1/10 + 8*cos(4x)
    f''(x) = -32*sin(4x)

Условие экстремума f'(x) = 0:
    1/10 + 8*cos(4x) = 0
    cos(4x) = -1/80 = -0.0125
    4x = arccos(-0.0125) ≈ 1.583 или 4x = 2π - 1.583 ≈ 4.700
    x ≈ 0.396 или x ≈ 1.175

Проверка второй производной:
    f''(0.396) = -32*sin(1.583) ≈ -32 < 0  (максимум)
    f''(1.175) = -32*sin(4.700) ≈ +32 > 0  (минимум)

Таким образом, на интервале [0, 4]:
    - x ≈ 1.175 - локальный минимум
    - x ≈ 0.396 - локальный максимум
    - x ≈ 1.175 + π/2 ≈ 2.746 - следующий максимум
    - x ≈ 1.175 + π ≈ 3.317 - следующий минимум

Глобальный минимум находится в точке x ≈ 3.317
    """)
    
    # 方法1：标准折线法（单初始点）
    print("=" * 80)
    print("МЕТОД 1: СТАНДАРТНЫЙ МЕТОД ЛОМАННЫХ")
    print("=" * 80)
    x_min_std, f_min_std, n_calls_std, history_std = broken_line_method(f_sin, a, b, eps=eps)
    print(f"\nРезультат:")
    print(f"   x_min = {x_min_std:.8f}")
    print(f"   f(x_min) = {f_min_std:.12f}")
    print(f"   Количество вызовов функции: {n_calls_std}")
    
    # 方法2：多初始点优化（增加初始点数量，确保覆盖全局最小值区域）
    print("\n")
    x_min_multi, f_min_multi, n_calls_multi, results_multi, history_multi = \
        multi_start_optimization(f_sin, a, b, broken_line_method, eps=eps, n_starts=10)
    
    # 方法3：随机初始点优化（增加随机点数量）
    print("\n")
    x_min_rand, f_min_rand, n_calls_rand, results_rand, history_rand = \
        random_start_optimization(f_sin, a, b, broken_line_method, eps=eps, n_random=15, seed=42)
    
    # 方法4：混合方法（黄金分割 + 牛顿）
    print("\n")
    x_min_hybrid, f_min_hybrid, n_calls_hybrid, history_hybrid = hybrid_optimization(f_sin, a, b, eps=eps)
    
    # 比较所有方法
    print("\n" + "=" * 80)
    print("СРАВНЕНИЕ МЕТОДОВ")
    print("=" * 80)
    print(f"\n{'Метод':<35} {'x_min':<15} {'f(x_min)':<15} {'Вызовы':<10}")
    print("-" * 80)
    
    methods_results = [
        ("Стандартный метод ломанных", x_min_std, f_min_std, n_calls_std),
        ("Мультистарт (6 точек)", x_min_multi, f_min_multi, n_calls_multi),
        ("Случайная инициализация (8 точек)", x_min_rand, f_min_rand, n_calls_rand),
        ("Гибридный метод", x_min_hybrid, f_min_hybrid, n_calls_hybrid),
    ]
    
    best_f = float('inf')
    best_method = None
    
    for name, x, f_val, calls in methods_results:
        marker = " ***" if f_val < best_f else ""
        print(f"{name:<35} {x:<15.8f} {f_val:<15.12f} {calls:<10}{marker}")
        if f_val < best_f:
            best_f = f_val
            best_method = name
    
    print("-" * 80)
    print(f"\nЛУЧШИЙ МЕТОД: {best_method}")
    print(f"f(x_min) = {best_f:.12f}")
    
    # 分析允许的初始近似范围
    print("\n" + "=" * 80)
    print("АНАЛИЗ ДОПУСТИМЫХ НАЧАЛЬНЫХ ПРИБЛИЖЕНИЙ")
    print("=" * 80)
    print("""
Для сходимости метода Ньютона к глобальному минимуму необходимо,
чтобы начальное приближение попадало в область притяжения этого минимума.

На интервале [0, 4] функция имеет:
    - Локальный максимум: x ≈ 0.396
    - Локальный минимум: x ≈ 1.175
    - Локальный максимум: x ≈ 2.746  
    - Локальный минимум: x ≈ 3.317 (глобальный)

Области притяжения:
    - Для минимума x ≈ 1.175: начальное приближение ∈ (0.396, 2.746)
    - Для минимума x ≈ 3.317: начальное приближение ∈ (2.746, 4.0)

Метод Ньютона сходится к ближайшему экстремуму,
поэтому для поиска глобального минимума (x ≈ 3.317)
начальное приближение должно быть в диапазоне (2.746, 4.0).

Если начальное приближение < 2.746, метод сойдется к локальному минимуму x ≈ 1.175.

РЕКОМЕНДАЦИИ:
1. Мультистарт: Использовать равномерно распределенные начальные точки
2. Случайная инициализация: Увеличить количество случайных точек для надежности
3. Гибридный метод: Начинать с глобального поиска, затем локальное уточнение
    """)
    
    # 使用最佳结果绘制图形
    best_history = history_hybrid if f_min_hybrid <= min(f_min_multi, f_min_rand, f_min_std) else \
                   (history_multi if f_min_multi <= min(f_min_rand, f_min_std) else 
                    (history_rand if f_min_rand <= f_min_std else history_std))
    best_x = x_min_hybrid if f_min_hybrid <= min(f_min_multi, f_min_rand, f_min_std) else \
             (x_min_multi if f_min_multi <= min(f_min_rand, f_min_std) else 
              (x_min_rand if f_min_rand <= f_min_std else x_min_std))
    best_f = f_min_hybrid if f_min_hybrid <= min(f_min_multi, f_min_rand, f_min_std) else \
             (f_min_multi if f_min_multi <= min(f_min_rand, f_min_std) else 
              (f_min_rand if f_min_rand <= f_min_std else f_min_std))
    
    # 绘制结果
    plot_f_sin_results(best_history, a, b, best_x, best_f, methods_results)
    
    return best_x, best_f, n_calls_multi + n_calls_rand + n_calls_hybrid + n_calls_std


def plot_f_sin_results(history, a, b, x_min, f_min, methods_results=None):
    """绘制 f_sin 最小化结果"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 左图：函数图像和最小化过程
    ax1 = axes[0]
    x_range = np.linspace(a, b, 1000)
    y_range = [f_sin(x) for x in x_range]
    
    ax1.plot(x_range, y_range, 'b-', linewidth=2, label='f_sin(x) = x/10 + 2*sin(4x)')
    
    # 标记极值点
    ax1.axvline(x=0.396, color='orange', linestyle='--', alpha=0.5, label='максимум x≈0.396')
    ax1.axvline(x=1.175, color='green', linestyle='--', alpha=0.5, label='минимум x≈1.175')
    ax1.axvline(x=2.746, color='orange', linestyle='--', alpha=0.5)
    ax1.axvline(x=3.317, color='red', linestyle='--', alpha=0.5, label='глоб. минимум x≈3.317')
    
    # 绘制迭代过程
    hist_x = [h[0] for h in history]
    hist_y = [h[1] for h in history]
    ax1.scatter(hist_x, hist_y, c='red', s=30, zorder=5, alpha=0.7)
    ax1.scatter([hist_x[-1]], [hist_y[-1]], c='green', s=100, marker='*', 
                zorder=6, label=f'результат: x={hist_x[-1]:.4f}')
    
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('f(x)', fontsize=12)
    ax1.set_title('Метод ломанных для f_sin(x)', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    
    # 右图：方法比较
    ax2 = axes[1]
    
    if methods_results:
        # 绘制方法比较柱状图
        method_names = [name[:20] for name, _, _, _ in methods_results]
        f_values = [f_val for _, _, f_val, _ in methods_results]
        colors = ['lightblue', 'lightgreen', 'lightyellow', 'lightcoral']
        
        bars = ax2.barh(method_names, f_values, color=colors)
        ax2.set_xlabel('f(x_min)', fontsize=12)
        ax2.set_title('Сравнение методов', fontsize=14)
        ax2.grid(True, alpha=0.3, axis='x')
        
        # 在柱状图上标注数值
        for bar, f_val in zip(bars, f_values):
            width = bar.get_width()
            ax2.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{f_val:.6f}', ha='left', va='center', fontsize=9)
    else:
        # 绘制导数分析
        def f_sin_derivative(x):
            return 0.1 + 8*np.cos(4*x)
        
        y_deriv = [f_sin_derivative(x) for x in x_range]
        
        ax2.plot(x_range, y_deriv, 'r-', linewidth=2, label="f'(x) = 0.1 + 8*cos(4x)")
        ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax2.axvline(x=1.175, color='green', linestyle='--', alpha=0.5, label='минимум')
        ax2.axvline(x=3.317, color='red', linestyle='--', alpha=0.5, label='глоб. минимум')
        
        ax2.set_xlabel('x', fontsize=12)
        ax2.set_ylabel("f'(x)", fontsize=12)
        ax2.set_title('Производная f_sin(x)', fontsize=14)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig('f_sin_optimization.png', dpi=150, bbox_inches='tight')
    print(f"График сохранен: f_sin_optimization.png")
    plt.close()


# ============================================
# 其他函数和主程序
# ============================================

def main():
    """主函数"""
    
    print("=" * 80)
    print("ЗАДАЧА 3: МИНИМИЗАЦИЯ f_sin(x) = x/10 + 2*sin(4x)")
    print("=" * 80)
    
    run_f_sin_optimization()
    
    print("\n" + "=" * 80)
    print("ЗАДАЧА ВЫПОЛНЕНА!")
    print("=" * 80)


if __name__ == "__main__":
    main()
