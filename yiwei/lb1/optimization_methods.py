import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, List
from scipy.optimize import minimize

# ============================================
# SciPy minimize 优化结果
# ============================================

def print_scipy_results():
    """使用 SciPy 的 minimize 函数找到三个目标函数的内置包优化结果"""
    print("=" * 60)
    print("SciPy minimize 内置包优化结果 (BFGS 方法)")
    print("=" * 60)
    print("说明: minimize 函数用于最小化标量函数，需要三个主要参数:")
    print("  1. 优化目标函数 (f)")
    print("  2. 初始猜测值 (x0)")
    print("  3. 优化方法 ('BFGS' - 拟牛顿法)")
    print("=" * 60)
    
    # 函数1: f(x) = x^4 + x^2 + x + 1
    print("\n【函数 1】f(x) = x^4 + x^2 + x + 1, x ∈ [-1, 0]")
    result1 = minimize(f, x0=-0.5, method='L-BFGS-B', bounds=[(-1, 0)])
    print(f"  初始猜测: x0 = -0.5")
    print(f"  优化方法: L-BFGS-B (带边界的拟牛顿法)")
    print(f"  最优解: x = {result1.x[0]:.8f}")
    print(f"  最小值: f(x) = {result1.fun:.8f}")
    print(f"  迭代次数: {result1.nit}")
    print(f"  函数计算次数: {result1.nfev}")
    print(f"  是否成功: {result1.success}")
    
    # 函数2: f_exp(x) = e^x - 1 - x - x^2/2 - x^3/6
    print("\n【函数 2】f_exp(x) = e^x - 1 - x - x^2/2 - x^3/6, x ∈ [-5, 5]")
    result2 = minimize(f_exp, x0=0.0, method='L-BFGS-B', bounds=[(-5, 5)])
    print(f"  初始猜测: x0 = 0.0")
    print(f"  优化方法: L-BFGS-B (带边界的拟牛顿法)")
    print(f"  最优解: x = {result2.x[0]:.8f}")
    print(f"  最小值: f(x) = {result2.fun:.8f}")
    print(f"  迭代次数: {result2.nit}")
    print(f"  函数计算次数: {result2.nfev}")
    print(f"  是否成功: {result2.success}")
    
    # 函数3: f_sin(x) = x/10 + 2*sin(4x)
    print("\n【函数 3】f_sin(x) = x/10 + 2*sin(4x), x ∈ [0, 4]")
    result3 = minimize(f_sin, x0=2.0, method='L-BFGS-B', bounds=[(0, 4)])
    print(f"  初始猜测: x0 = 2.0")
    print(f"  优化方法: L-BFGS-B (带边界的拟牛顿法)")
    print(f"  最优解: x = {result3.x[0]:.8f}")
    print(f"  最小值: f(x) = {result3.fun:.8f}")
    print(f"  迭代次数: {result3.nit}")
    print(f"  函数计算次数: {result3.nfev}")
    print(f"  是否成功: {result3.success}")
    
    print("\n" + "=" * 60)
    print("SciPy 优化结果汇总")
    print("=" * 60)
    print(f"{'函数':<20} {'x_min':<12} {'f(x_min)':<15} {'计算次数':<10}")
    print("-" * 60)
    print(f"{'f(x)':<20} {result1.x[0]:<12.6f} {result1.fun:<15.8f} {result1.nfev:<10}")
    print(f"{'f_exp(x)':<20} {result2.x[0]:<12.6f} {result2.fun:<15.8f} {result2.nfev:<10}")
    print(f"{'f_sin(x)':<20} {result3.x[0]:<12.6f} {result3.fun:<15.8f} {result3.nfev:<10}")
    print("=" * 60)
    
    return result1, result2, result3


# ============================================
# Целевые функции
# ============================================

def f(x):
    """Задача 1: f(x) = x^4 + x^2 + x + 1, x ∈ [-1, 0]"""
    return x**4 + x**2 + x + 1


def f_exp(x):
    """Задача 2: f(x) = e^x - 1 - x - x^2/2 - x^3/6, x ∈ [-5, 5]"""
    return np.exp(x) - 1 - x - x**2/2 - x**3/6


def f_sin(x):
    """Задача 3: f_sin(x) = x/10 + 2*sin(4x), x ∈ [0, 4]"""
    return x/10 + 2*np.sin(4*x)


# ============================================
# Методы оптимизации
# ============================================

def bitwise_search_method(f: Callable, a: float, b: float, 
                          p: int = 10, q: float = 0.5, 
                          eps: float = 1e-6, max_iter: int = 10000) -> Tuple[float, float, int, List]:
    """Метод поразрядного поиска"""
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


def golden_section_method(f: Callable, a: float, b: float, 
                          eps: float = 1e-6, max_iter: int = 1000) -> Tuple[float, float, int, List]:
    """Метод золотого сечения"""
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


def broken_line_method(f, a, b, L=None, eps=1e-2, max_iter=1000, x0=None):

    n_calls = 0
    history = []

    # 如果未提供L，自动估计Lipschitz常数
    if L is None:
        n_samples = 100
        max_slope = 0.0
        x_samples = np.linspace(a, b, n_samples)
        y_samples = [f(x) for x in x_samples]
        for i in range(len(x_samples) - 1):
            if abs(x_samples[i+1] - x_samples[i]) > 1e-10:
                slope = abs(y_samples[i+1] - y_samples[i]) / abs(x_samples[i+1] - x_samples[i])
                max_slope = max(max_slope, slope)
        L = max(max_slope * 1.5, 1.0)  # 乘1.5确保L足够大

    x_left, x_right = a, b
    y_left, y_right = f(x_left), f(x_right)
    n_calls += 2
    history.append((x_left, y_left))
    history.append((x_right, y_right))

    if x0 is not None and a <= x0 <= b and x0 not in [x_left, x_right]:
        y0 = f(x0)
        n_calls += 1
        history.append((x0, y0))

    points = [(h[0], h[1]) for h in history]
    
    for iteration in range(max_iter):
        points.sort(key=lambda p: p[0])

        min_lower_bound = float('inf')
        best_x = (points[0][0] + points[-1][0]) / 2
        
        for i in range(len(points) - 1):
            xi, yi = points[i]
            xj, yj = points[i + 1]

            x_intersect = (xi + xj) / 2 + (yj - yi) / (2 * L)
            # 确保交点在区间内
            if xi <= x_intersect <= xj:
                # 计算该点的下界值
                lower_bound = yi - L * (x_intersect - xi)
                if lower_bound < min_lower_bound:
                    min_lower_bound = lower_bound
                    best_x = x_intersect
        
        if min_lower_bound == float('inf'):
            best_x = (points[0][0] + points[-1][0]) / 2
        
        best_x = max(a, min(b, best_x))
        
        x_range = points[-1][0] - points[0][0]
        if x_range < eps:
            break
        
        y_new = f(best_x)
        n_calls += 1
        history.append((best_x, y_new))
        
        points.append((best_x, y_new))
        
        if len(points) > max_iter // 2:
            points.sort(key=lambda p: p[1])
            points = points[:max_iter // 4]
            points.sort(key=lambda p: p[0])
    
    best_point = min(history, key=lambda p: p[1])
    x_min, y_min = best_point
    
    return x_min, y_min, n_calls, history


# ============================================
# 辅助函数
# ============================================

def compute_derivatives_numerical(f: Callable, x: float, h: float = 1e-7) -> Tuple[float, float]:
    """Численное вычисление производных"""
    fx_plus = f(x + h)
    fx_minus = f(x - h)
    fx = f(x)
    df = (fx_plus - fx_minus) / (2 * h)
    d2f = (fx_plus - 2 * fx + fx_minus) / (h ** 2)
    return df, d2f


def _plot_method(ax, x_range, y_range, history, title, color):
    """Отрисовка одного метода оптимизации"""
    ax.plot(x_range, y_range, 'b-', linewidth=2, alpha=0.5, label='f(x)')
    hist_x = [h[0] for h in history]
    hist_f = [h[1] for h in history]
    
    step = max(1, len(hist_x) // 50)
    ax.scatter(hist_x[::step], hist_f[::step], c=color, s=30, zorder=5, 
               alpha=0.7, label=f'Точки итераций ({len(hist_x)} раз)')
    ax.scatter([hist_x[-1]], [hist_f[-1]], c='green', s=100, marker='*', 
               zorder=6, label=f'Минимум: x={hist_x[-1]:.4f}')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('f(x)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)


def _plot_convergence(histories, labels, colors, eps, filename):
    """Отрисовка сравнения сходимости"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for (h, label, color) in zip(histories, labels, colors):
        iterations = list(range(1, len(h) + 1))
        f_values = [hi[1] for hi in h]
        ax.plot(iterations, f_values, linewidth=1.5, marker='o', markersize=3,
                alpha=0.7, label=f'{label} ({len(h)} раз)')
    
    ax.set_xlabel('Количество вычислений функции', fontsize=12)
    ax.set_ylabel('f(x)', fontsize=12)
    ax.set_title(f'Сравнение сходимости методов (ε = {eps})', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"График сходимости сохранен: {filename}")
    plt.close()


def _run_methods(f, a, b, eps, name=""):
    """Запуск трёх методов оптимизации и возврат результатов"""
    print(f"\n{'='*60}")
    print(f"Задача оптимизации: {name}")
    print(f"Интервал: [{a}, {b}], Точность: ε = {eps}")
    print(f"{'='*60}")
    
    results = []
    
    x1, f1, n1, h1 = bitwise_search_method(f, a, b, p=10, q=0.5, eps=eps)
    results.append(("Метод поразрядного поиска", x1, f1, n1, h1))
    print(f"\nМетод поразрядного поиска: x={x1:.6f}, f(x)={f1:.6f}, Вычислений={n1}")
    
    x2, f2, n2, h2 = golden_section_method(f, a, b, eps=eps)
    results.append(("Метод золотого сечения", x2, f2, n2, h2))
    print(f"Метод золотого сечения: x={x2:.6f}, f(x)={f2:.6f}, Вычислений={n2}")
    
    x3, f3, n3, h3 = broken_line_method(f, a, b, eps=eps)
    results.append(("Метод ломаных", x3, f3, n3, h3))
    print(f"Метод ломаных: x={x3:.6f}, f(x)={f3:.6f}, Вычислений={n3}")
    
    print(f"\n{'='*60}")
    print("Сводка результатов")
    print(f"{'='*60}")
    print(f"{'Метод':<25} {'x_min':<12} {'f(x_min)':<12} {'Вычислений':<10}")
    print("-" * 65)
    for name_m, xm, fm, nm, _ in results:
        print(f"{name_m:<25} {xm:<12.6f} {fm:<12.6f} {nm:<10}")
    
    return results


def _plot_results(results, a, b, eps, func_name, filename):
    """Отрисовка результатов оптимизации"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    x_range = np.linspace(a - 0.2, b + 0.2, 1000)
    
    if 'exp' in func_name.lower():
        y_range = [f_exp(x) for x in x_range]
    else:
        y_range = [f(x) for x in x_range]
    
    ax1 = axes[0, 0]
    ax1.plot(x_range, y_range, 'b-', linewidth=2, label=func_name)
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('f(x)', fontsize=12)
    ax1.set_title('Исходная функция', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    colors = ['red', 'green', 'purple']
    positions = [(0, 1), (1, 0), (1, 1)]
    
    for (name_m, xm, fm, nm, hm), color, pos in zip(results, colors, positions):
        _plot_method(axes[pos], x_range, y_range, hm, 
                     f'{name_m} (ε={eps})', color)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"\nРезультаты сохранены: {filename}")
    plt.close()
    
    histories = [r[4] for r in results]
    labels = [r[0] for r in results]
    _plot_convergence(histories, labels, colors, eps, f'convergence_{func_name}.png')


# ============================================
# 问题3：f_sin 多初始点优化
# ============================================

def multi_start_optimization(f: Callable, a: float, b: float, 
                              method: Callable, eps: float = 1e-6,
                              n_starts: int = 5) -> Tuple[float, float, int, List, List]:
    """Мульти-старт оптимизация"""
    initial_points = np.linspace(a + 0.1, b - 0.1, n_starts)
    
    all_results = []
    best_f = float('inf')
    best_result = None
    total_calls = 0
    
    print(f"\n{'='*60}")
    print("Мульти-старт оптимизация")
    print(f"{'='*60}")
    print(f"Количество начальных точек: {n_starts}")
    print(f"\n{'Начальная точка':<12} {'Результат x':<12} {'f(x)':<12} {'Вычислений':<10} {'Тип':<10}")
    print("-" * 70)
    
    for x0 in initial_points:
        a_local = max(a, x0 - 0.5)
        b_local = min(b, x0 + 0.5)
        
        x_res, f_res, n_calls, history = method(f, a_local, b_local, eps=eps, x0=x0)
        total_calls += n_calls
        
        _, d2f = compute_derivatives_numerical(f, x_res)
        ext_type = "Минимум" if d2f > 0 else ("Максимум" if d2f < 0 else "Седловая точка")
        
        result = {'initial': x0, 'x': x_res, 'f': f_res, 'calls': n_calls, 
                  'type': ext_type, 'history': history}
        all_results.append(result)
        
        print(f"{x0:<12.6f} {x_res:<12.6f} {f_res:<12.6f} {n_calls:<10} {ext_type:<10}")
        
        if f_res < best_f:
            best_f = f_res
            best_result = result
    
    print("-" * 70)
    print(f"\nЛучший результат:")
    print(f"   x_best = {best_result['x']:.8f}")
    print(f"   f(x_best) = {best_result['f']:.12f}")
    print(f"   Общее количество вычислений функции: {total_calls}")
    
    return best_result['x'], best_result['f'], total_calls, all_results, best_result['history']


def hybrid_optimization(f: Callable, a: float, b: float, eps: float = 1e-6) -> Tuple[float, float, int, List]:
    """Гибридный метод: золотое сечение + Ньютон"""
    print(f"\n{'='*60}")
    print("Гибридный метод: золотое сечение + Ньютон")
    print(f"{'='*60}")
    
    print("\n[Этап 1] Глобальный поиск методом золотого сечения...")
    coarse_eps = (b - a) * 0.05
    x_coarse, f_coarse, n_calls_gs, history_gs = golden_section_method(f, a, b, eps=coarse_eps)
    print(f"   Приблизительное решение: x = {x_coarse:.6f}, f(x) = {f_coarse:.6f}")
    print(f"   Количество вычислений: {n_calls_gs}")
    
    print("\n[Этап 2] Локальная оптимизация методом Ньютона...")
    delta = (b - a) * 0.1
    a_local = max(a, x_coarse - delta)
    b_local = min(b, x_coarse + delta)
    
    x_refined, f_refined, n_calls_bl, history_bl = broken_line_method(f, a_local, b_local, eps=eps, x0=x_coarse)
    print(f"   Точное решение: x = {x_refined:.8f}, f(x) = {f_refined:.12f}")
    print(f"   Количество вычислений: {n_calls_bl}")
    
    total_history = history_gs + history_bl
    total_calls = n_calls_gs + n_calls_bl
    
    print(f"\nИтого:")
    print(f"   x_best = {x_refined:.8f}")
    print(f"   f(x_best) = {f_refined:.12f}")
    print(f"   Общее количество вычислений функции: {total_calls}")
    
    return x_refined, f_refined, total_calls, total_history


def run_f_sin_optimization():
    """Задача 3: минимизация f_sin(x) = x/10 + 2*sin(4x)"""
    a, b = 0.0, 4.0
    eps = 1e-6
    
    print("=" * 60)
    print("Задача 3: Минимизация f_sin(x) = x/10 + 2*sin(4x)")
    print("=" * 60)
    print(f"Интервал: x ∈ [{a}, {b}]")
    print(f"Точность: ε = {eps}")
    
    print("\n" + "=" * 60)
    print("Аналитическое решение")
    print("=" * 60)
    print("""
f'(x) = 0.1 + 8*cos(4x) = 0  =>  cos(4x) = -0.0125
Экстремумы: x ≈ 0.396 (максимум), x ≈ 1.175 (минимум)
       x ≈ 2.746 (максимум), x ≈ 3.317 (глобальный минимум)
""")
    
    # Метод 1: Стандартный метод ломаных
    print("=" * 60)
    print("Метод 1: Стандартный метод ломаных")
    print("=" * 60)
    x_std, f_std, n_std, h_std = broken_line_method(f_sin, a, b, eps=eps)
    print(f"Результат: x = {x_std:.8f}, f(x) = {f_std:.12f}, Вычислений = {n_std}")
    
    # Метод 2: Мульти-старт оптимизация
    x_multi, f_multi, n_multi, _, h_multi = multi_start_optimization(f_sin, a, b, broken_line_method, eps=eps, n_starts=8)
    
    # Сравнение результатов
    print("\n" + "=" * 60)
    print("Сравнение методов")
    print("=" * 60)
    print(f"{'Метод':<25} {'x_min':<12} {'f(x_min)':<15} {'Вычислений':<10}")
    print("-" * 75)
    
    methods = [
        ("Стандартный метод ломаных", x_std, f_std, n_std),
        ("Мульти-старт оптимизация", x_multi, f_multi, n_multi),
    ]
    
    best_f = float('inf')
    best_history = h_std
    best_x = x_std
    for name, x, f_val, calls in methods:
        marker = " ***" if f_val < best_f else ""
        print(f"{name:<25} {x:<12.8f} {f_val:<15.12f} {calls:<10}{marker}")
        if f_val < best_f:
            best_f = f_val
            best_history = h_multi if name == "Мульти-старт оптимизация" else h_std
            best_x = x
    
    # Построение графиков
    plot_f_sin_results(best_history, a, b, best_x, best_f)


def plot_f_sin_results(history, a, b, x_min, f_min):
    """Отрисовка результатов оптимизации f_sin"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x_range = np.linspace(a, b, 1000)
    y_range = [f_sin(x) for x in x_range]
    
    ax1 = axes[0]
    ax1.plot(x_range, y_range, 'b-', linewidth=2, label='f_sin(x) = x/10 + 2*sin(4x)')
    ax1.axvline(x=0.396, color='orange', linestyle='--', alpha=0.5, label='Максимум x≈0.396')
    ax1.axvline(x=1.175, color='green', linestyle='--', alpha=0.5, label='Минимум x≈1.175')
    ax1.axvline(x=2.746, color='orange', linestyle='--', alpha=0.5)
    ax1.axvline(x=3.317, color='red', linestyle='--', alpha=0.5, label='Глобальный минимум x≈3.317')
    
    hist_x = [h[0] for h in history]
    hist_y = [h[1] for h in history]
    ax1.scatter(hist_x, hist_y, c='red', s=30, zorder=5, alpha=0.7)
    ax1.scatter([hist_x[-1]], [hist_y[-1]], c='green', s=100, marker='*', 
                zorder=6, label=f'Результат: x={hist_x[-1]:.4f}')
    
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('f(x)', fontsize=12)
    ax1.set_title('Процесс оптимизации f_sin(x)', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)
    
    ax2 = axes[1]
    def f_sin_derivative(x):
        return 0.1 + 8*np.cos(4*x)
    y_deriv = [f_sin_derivative(x) for x in x_range]
    
    ax2.plot(x_range, y_deriv, 'r-', linewidth=2, label="f'(x) = 0.1 + 8*cos(4x)")
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.axvline(x=1.175, color='green', linestyle='--', alpha=0.5, label='Минимум')
    ax2.axvline(x=3.317, color='red', linestyle='--', alpha=0.5, label='Глобальный минимум')
    
    ax2.set_xlabel('x', fontsize=12)
    ax2.set_ylabel("f'(x)", fontsize=12)
    ax2.set_title('Производная f_sin(x)', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig('f_sin_optimization.png', dpi=150, bbox_inches='tight')
    print(f"\nГрафик результатов сохранен: f_sin_optimization.png")
    plt.close()


# ============================================
# Точность сравнения
# ============================================

def compare_precision():
    """Сравнение производительности методов при разной точности"""
    a, b = -1.0, 0.0
    epsilons = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    k_values = [2, 3, 4, 5, 6]
    
    print(f"\n{'='*60}")
    print("Сравнение методов при разной точности")
    print(f"{'='*60}")
    print(f"{'ε=10^-k':<12} {'Метод поразрядного поиска':<25} {'Метод золотого сечения':<25} {'Метод ломаных':<20}")
    print("-" * 85)
    
    bitwise_calls, golden_calls, broken_calls = [], [], []
    
    for eps, k in zip(epsilons, k_values):
        _, _, n1, _ = bitwise_search_method(f, a, b, p=10, q=0.5, eps=eps)
        _, _, n2, _ = golden_section_method(f, a, b, eps=eps)
        _, _, n3, _ = broken_line_method(f, a, b, eps=eps)
        
        bitwise_calls.append(n1)
        golden_calls.append(n2)
        broken_calls.append(n3)
        
        print(f"{k:<12} {n1:<25} {n2:<25} {n3:<20}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(k_values, bitwise_calls, 'o-', color='red', linewidth=2, markersize=8, label='Метод поразрядного поиска')
    ax.plot(k_values, golden_calls, 's-', color='green', linewidth=2, markersize=8, label='Метод золотого сечения')
    ax.plot(k_values, broken_calls, '^-', color='purple', linewidth=2, markersize=8, label='Метод ломаных')
    
    ax.set_xlabel('Точность k (ε = 10^-k)', fontsize=12)
    ax.set_ylabel('Количество вычислений функции', fontsize=12)
    ax.set_title('Зависимость количества итераций от точности', fontsize=14)
    ax.set_xticks(k_values)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('precision_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\nГрафик сравнения точности сохранен: precision_comparison.png")
    plt.close()


# ============================================
# 主函数
# ============================================

def main():
    """Главная функция"""
    
    # 首先打印 SciPy minimize 的内置包优化结果
    print_scipy_results()
    
    # Задача 1
    results1 = _run_methods(f, -1.0, 0.0, 1e-2, "f(x) = x^4 + x^2 + x + 1")
    _plot_results(results1, -1.0, 0.0, 1e-2, "f(x) = x⁴ + x² + x + 1", "optimization_results.png")
    
    # Сравнение точности
    compare_precision()
    
    # Задача 2
    results2 = _run_methods(f_exp, -5.0, 5.0, 1e-4, "f(x) = e^x - 1 - x - x^2/2 - x^3/6")
    _plot_results(results2, -5.0, 5.0, 1e-4, "f_exp(x)", "optimization_results_exp.png")
    
    # Задача 3
    run_f_sin_optimization()
    
    print(f"\n{'='*60}")
    print("Все задачи выполнены!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
