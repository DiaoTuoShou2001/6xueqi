#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验 5: 多维函数最小化 - 随机搜索方法
变体 2:
- Метод наилучшей пробы (最佳样本法)
- Метод случайного поиска с возвратом при неудачном шаге (带返回的随机搜索)
"""

import numpy as np
from typing import Tuple, List, Callable
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams


# ============================================================================
# 测试函数定义
# ============================================================================

def himmelblau(x: np.ndarray) -> float:
    """
    Himmelblau 函数
    f(x₁,x₂) = 100(x₁² + x₂ - 11)² + (x₁ + x₂² - 7)²
    有 4 个局部最小值，值均为 0:
      (3, 2), (-2.805118, 3.131312), (-3.779310, -3.283186), (3.584428, -1.848126)
    """
    return 100 * (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2


def quadratic_func(x: np.ndarray) -> float:
    """
    二次函数 (来自前一个作业)
    f(x) = 129x₁² - 256x₁x₂ + 129x₂² - 51x₁ - 149x₂ - 27
    最小值点：通过求解梯度方程组得到
    ∇f = [258x₁ - 256x₂ - 51, -256x₁ + 258x₂ - 149] = 0
    解得：x₁ ≈ 49.904669, x₂ ≈ 50.095331
    最小值：f* ≈ -5031.6712062257
    """
    return 129 * x[0]**2 - 256 * x[0] * x[1] + 129 * x[1]**2 - 51 * x[0] - 149 * x[1] - 27


# ============================================================================
# 方法 1: Метод наилучшей пробы (最佳样本法)
# ============================================================================

def best_sample_method(
    f: Callable,
    x0: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 1000,
    n_samples: int = 8,
    initial_step: float = 1.0,
    step_reduction: float = 0.5,
    seed: int = None
) -> Tuple[np.ndarray, float, int, int, List[np.ndarray]]:
    """
    最佳样本法 (Метод наилучшей пробы)

    算法原理:
    1. 在当前点周围随机生成 n_samples 个样本点
    2. 选择使函数值最小的样本点作为下一个迭代点
    3. 如果找到更好的点，则步长保持不变或增大
    4. 如果没有找到更好的点，则减小步长
    5. 当步长小于容差时停止

    参数:
        f: 目标函数
        x0: 初始点
        tol: 收敛容差 (步长阈值)
        max_iter: 最大迭代次数
        n_samples: 每次迭代的样本数量
        initial_step: 初始步长
        step_reduction: 步长缩减因子 (失败时)
        seed: 随机种子

    返回:
        x_opt: 最优解
        f_opt: 最优值
        iterations: 迭代次数
        func_evals: 函数计算次数
        history: 迭代点历史
    """
    if seed is not None:
        np.random.seed(seed)

    n = len(x0)
    x = x0.copy().astype(float)
    f_x = f(x)
    func_evals = 1
    iterations = 0
    step_size = initial_step
    history = [x.copy()]

    for iteration in range(max_iter):
        iterations += 1
        best_x = x.copy()
        best_f = f_x
        success = False

        # 生成 n_samples 个随机样本点
        for _ in range(n_samples):
            # 在当前点周围生成随机扰动
            direction = np.random.randn(n)
            direction = direction / np.linalg.norm(direction)  # 单位化
            candidate = x + step_size * direction
            f_candidate = f(candidate)
            func_evals += 1

            if f_candidate < best_f:
                best_f = f_candidate
                best_x = candidate
                success = True

        # 更新当前点
        if success:
            x = best_x
            f_x = best_f
            # 成功时可以适当增大步长或保持不变
            step_size = min(step_size * 1.1, initial_step)  # 最多恢复到初始步长
        else:
            # 失败时减小步长
            step_size *= step_reduction

        history.append(x.copy())

        # 收敛判断：步长小于容差
        if step_size < tol:
            break

    return x, f_x, iterations, func_evals, history


# ============================================================================
# 方法 2: Метод случайного поиска с возвратом при неудачном шаге
#        (带返回的随机搜索 - 失败时向反方向步进)
# ============================================================================

def random_search_with_return(
    f: Callable,
    x0: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 1000,
    initial_step: float = 1.0,
    step_increase: float = 1.3,
    step_decrease: float = 0.5,
    seed: int = None
) -> Tuple[np.ndarray, float, int, int, List[np.ndarray]]:
    """
    带返回的随机搜索 (失败时向反方向步进)

    算法原理:
    1. 在当前点沿随机方向进行试探性步进
    2. 如果新点更好，则接受并可能增大步长
    3. 如果新点更差，则向反方向步进
    4. 如果反方向也不成功，则回到原点并减小步长
    5. 当步长小于容差时停止

    参数:
        f: 目标函数
        x0: 初始点
        tol: 收敛容差 (步长阈值)
        max_iter: 最大迭代次数
        initial_step: 初始步长
        step_increase: 步长增大因子 (成功时)
        step_decrease: 步长减小因子 (失败时)
        seed: 随机种子

    返回:
        x_opt: 最优解
        f_opt: 最优值
        iterations: 迭代次数
        func_evals: 函数计算次数
        history: 迭代点历史
    """
    if seed is not None:
        np.random.seed(seed)

    n = len(x0)
    x = x0.copy().astype(float)
    f_x = f(x)
    func_evals = 1
    iterations = 0
    step_size = initial_step
    history = [x.copy()]

    for iteration in range(max_iter):
        iterations += 1
        x_old = x.copy()
        f_old = f_x

        # 生成随机方向
        direction = np.random.randn(n)
        direction = direction / np.linalg.norm(direction)  # 单位化

        # 第一次试探
        candidate = x + step_size * direction
        f_candidate = f(candidate)
        func_evals += 1

        if f_candidate < f_x:
            # 成功：接受新点
            x = candidate
            f_x = f_candidate
            step_size *= step_increase  # 增大步长
        else:
            # 失败：尝试反方向
            candidate_back = x - step_size * direction
            f_candidate_back = f(candidate_back)
            func_evals += 1

            if f_candidate_back < f_x:
                # 反方向成功
                x = candidate_back
                f_x = f_candidate_back
                step_size *= step_increase
            else:
                # 两个方向都失败：回到原点，减小步长
                x = x_old
                f_x = f_old
                step_size *= step_decrease

        history.append(x.copy())

        # 收敛判断：步长小于容差
        if step_size < tol:
            break

    return x, f_x, iterations, func_evals, history


# ============================================================================
# 任务 3: 不同精度下的对比实验
# ============================================================================

def run_task3():
    """执行任务 3: 在 ε=10^{-k}, k=2,3,4,5 精度下比较两种方法"""

    # 任务 1,2,3 使用二次函数
    functions = [
        {
            "name": "二次函数",
            "func": quadratic_func,
            "x0": np.array([0.0, 0.0]),
            "optimal_x": np.array([49.904669, 50.095331]),
            "optimal_f": -5031.6712062257,
            "plot_range": ((30, 70), (30, 70))
        }
    ]

    tolerances = [1e-2, 1e-3, 1e-4, 1e-5]

    methods = [
        {
            "name": "Метод наилучшей пробы",
            "func": lambda f, x, tol: best_sample_method(f, x, tol=tol, n_samples=8, seed=42)
        },
        {
            "name": "Случайный поиск с возвратом",
            "func": lambda f, x, tol: random_search_with_return(f, x, tol=tol, seed=42)
        }
    ]

    results = []

    print("=" * 100)
    print("任务 3: 不同精度下的方法对比")
    print("变体 2: 最佳样本法 vs 带返回的随机搜索")
    print("=" * 100)

    for func_info in functions:
        print(f"\n{'='*100}")
        print(f"测试函数：{func_info['name']}")
        print(f"f(x) = 129x₁² - 256x₁x₂ + 129x₂² - 51x₁ - 149x₂ - 27")
        print(f"初始点：{func_info['x0']}")
        print(f"理论最优解：x*={func_info['optimal_x']}, f*={func_info['optimal_f']}")
        print("-" * 100)

        func_results = {
            "function": func_info["name"],
            "experiments": []
        }

        header = f"{'精度':<12} | {'方法':<22} | {'迭代次数':>8} | {'计算 f':>12} | {'f(x*)':>14} | {'误差':>12}"
        print(header)
        print("-" * len(header))

        for tol in tolerances:
            for method in methods:
                x_opt, f_opt, iters, fevals, hist = method["func"](
                    func_info["func"], func_info["x0"], tol=tol
                )
                error = abs(f_opt - func_info["optimal_f"])
                result = {
                    "tolerance": float(tol),
                    "method": method["name"],
                    "iterations": iters,
                    "function_evaluations": fevals,
                    "optimal_value": float(f_opt),
                    "optimal_point": x_opt.tolist(),
                    "error": float(error),
                    "history": [h.tolist() for h in hist]
                }
                func_results["experiments"].append(result)
                print(f"{tol:<12.0e} | {method['name']:<22} | {iters:>8d} | {fevals:>12d} | "
                      f"{f_opt:>14.6e} | {error:>12.6e}")

        results.append(func_results)

    with open("task3_results.json", "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print("任务 3 结果已保存至 task3_results.json")
    print("=" * 100)

    return results


def plot_task3(results: List[dict]):
    """任务 3 的可视化：等高线 + 迭代轨迹"""
    rcParams['font.sans-serif'] = ['DejaVu Sans', 'DejaVu Serif', 'Arial Unicode MS']
    rcParams['axes.unicode_minus'] = False

    for func_result in results:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        bs_data = [exp for exp in func_result["experiments"] if exp["method"] == "Метод наилучшей пробы"]
        rs_data = [exp for exp in func_result["experiments"] if exp["method"] == "Случайный поиск с возвратом"]

        # 取 tol=1e-3 的结果进行可视化
        exp_bs = [exp for exp in bs_data if exp["tolerance"] == 1e-3][0]
        exp_rs = [exp for exp in rs_data if exp["tolerance"] == 1e-3][0]

        f = quadratic_func
        prange = func_result.get("plot_range", ((30, 70), (30, 70)))
        xx, yy = np.meshgrid(np.linspace(prange[0][0], prange[0][1], 200),
                             np.linspace(prange[1][0], prange[1][1], 200))
        zz = np.array([f(np.array([xi, yi])) for xi, yi in zip(xx.flatten(), yy.flatten())]).reshape(xx.shape)

        # 左图：等高线 + 迭代轨迹
        ax = axes[0]
        z_min, z_max = zz.min(), zz.max()
        levels = np.linspace(z_min, z_max, 30)

        ax.contour(xx, yy, zz, levels=levels, cmap='viridis', alpha=0.7)
        plt.colorbar(ax.contour(xx, yy, zz, levels=levels, cmap='viridis'), ax=ax, label='f(x)')

        bs_hist = [np.array(h) for h in exp_bs["history"]]
        rs_hist = [np.array(h) for h in exp_rs["history"]]

        ax.plot([h[0] for h in bs_hist], [h[1] for h in bs_hist], 'o-', color='#1f77b4',
                linewidth=1.5, markersize=3, label='Метод наилучшей пробы', alpha=0.7)
        ax.plot([h[0] for h in rs_hist], [h[1] for h in rs_hist], 's-', color='#ff7f0e',
                linewidth=1.5, markersize=3, label='Случайный поиск с возвратом', alpha=0.7)

        ax.plot(bs_hist[0][0], bs_hist[0][1], 'g^', markersize=12, label='Начало')
        ax.plot(exp_bs["optimal_point"][0], exp_bs["optimal_point"][1], 'bv', markersize=10, label='Метод наилучшей пробы (конец)')
        ax.plot(exp_rs["optimal_point"][0], exp_rs["optimal_point"][1], 'r*', markersize=12, label='Случайный поиск (конец)')

        # 标注真实最小值点
        ox, oy = func_result.get("optimal_x", (49.904669, 50.095331))
        ax.plot(ox, oy, 'k+', markersize=14, markeredgewidth=2, label='Теоретический оптимум')

        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.set_title(f'{func_result["function"]} — Траектория сходимости (ε=10⁻³)')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        # 右图：函数计算次数柱状对比图
        ax2 = axes[1]
        tols = sorted(set(exp["tolerance"] for exp in func_result["experiments"]))
        bs_vals = []
        rs_vals = []
        for t in tols:
            e_bs = [exp for exp in bs_data if exp["tolerance"] == t][0]
            e_rs = [exp for exp in rs_data if exp["tolerance"] == t][0]
            bs_vals.append(e_bs["function_evaluations"])
            rs_vals.append(e_rs["function_evaluations"])

        x_pos = np.arange(len(tols))
        width = 0.35
        bars1 = ax2.bar(x_pos - width/2, bs_vals, width, label='Метод наилучшей пробы', color='#1f77b4')
        bars2 = ax2.bar(x_pos + width/2, rs_vals, width, label='Случайный поиск с возвратом', color='#ff7f0e')

        ax2.set_xlabel('Точность ε')
        ax2.set_ylabel('Вычисления функции')
        ax2.set_title(f'{func_result["function"]} — Сравнение вычислительных затрат')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels([f'10^{int(np.log10(t))}' for t in tols])
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        for bar in bars1:
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                     f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=9)
        for bar in bars2:
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                     f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        safe_name = func_result["function"].replace(" ", "_").replace("(", "").replace(")", "")
        filename = f'task3_{safe_name}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f'任务 3 图表已保存：{filename}')
        plt.close()


# ============================================================================
# 任务 4: 从不同初始点搜索 Himmelblau 函数的最小值
# ============================================================================

def run_task4():
    """执行任务 4: 从 5 个初始近似点搜索 Himmelblau 函数的最小值 (ε=10⁻³)"""

    f = himmelblau
    tol = 1e-3

    initial_points = [
        ("(5, 5)", np.array([5.0, 5.0])),
        ("(5, -5)", np.array([5.0, -5.0])),
        ("(0, 0)", np.array([0.0, 0.0])),
        ("(-5, 5)", np.array([-5.0, 5.0])),
        ("(5, 0)", np.array([5.0, 0.0])),
    ]

    true_minima = [
        ("Минимум 1 (3,2)", np.array([3.0, 2.0])),
        ("Минимум 2 (-2.81,3.13)", np.array([-2.805118, 3.131312])),
        ("Минимум 3 (-3.78,-3.28)", np.array([-3.779310, -3.283186])),
        ("Минимум 4 (3.58,-1.85)", np.array([3.584428, -1.848126])),
    ]

    methods = [
        ("Метод наилучшей пробы", lambda x, t: best_sample_method(f, x, tol=t, n_samples=8, seed=42)),
        ("Случайный поиск с возвратом", lambda x, t: random_search_with_return(f, x, tol=t, seed=42)),
    ]

    print("\n" + "=" * 120)
    print("任务 4: 从不同初始点搜索 Himmelblau 函数的最小值")
    print("f(x₁,x₂) = 100(x₁² + x₂ - 11)² + (x₁ + x₂² - 7)²")
    print(f"精度：ε = {tol:.0e}")
    print("=" * 120)

    all_results = []

    for x0_name, x0_val in initial_points:
        print(f"\n{'─'*120}")
        print(f"初始近似点：x₀ = {x0_name}")
        print("-" * 120)

        header = f"{'方法':<22} | {'迭代':>6} | {'f(x*)':>14} | {'x₁*':>12} | {'x₂*':>12} | {'最近最小值':>20}"
        print(header)
        print("-" * len(header))

        point_results = {"initial": x0_name, "initial_point": x0_val.tolist(), "methods": []}

        for method_name, method_func in methods:
            x_opt, f_opt, iters, fevals, hist = method_func(x0_val, tol)

            # 找到最近的真正最小值
            min_dist = float('inf')
            nearest_min = ""
            for name, mpt in true_minima:
                dist = np.linalg.norm(x_opt - mpt)
                if dist < min_dist:
                    min_dist = dist
                    nearest_min = name

            result = {
                "method": method_name,
                "iterations": iters,
                "function_evaluations": fevals,
                "optimal_value": float(f_opt),
                "optimal_point": x_opt.tolist(),
                "nearest_minimum": nearest_min,
                "distance_to_nearest": float(min_dist),
                "history": [h.tolist() for h in hist]
            }
            point_results["methods"].append(result)

            print(f"{method_name:<22} | {iters:>6d} | {f_opt:>14.6e} | "
                  f"{x_opt[0]:>12.6f} | {x_opt[1]:>12.6f} | {nearest_min:>20}")

        all_results.append(point_results)

    with open("task4_results.json", "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2, ensure_ascii=False)

    print(f"\n{'='*120}")
    print("任务 4 结果已保存至 task4_results.json")
    print("=" * 120)

    return all_results


def plot_task4(results: List[dict]):
    """任务 4 的可视化：所有初始点的收敛轨迹"""
    rcParams['font.sans-serif'] = ['DejaVu Sans', 'DejaVu Serif', 'Arial Unicode MS']
    rcParams['axes.unicode_minus'] = False

    f = himmelblau
    true_mins = [(3, 2, 'M1'), (-2.805118, 3.131312, 'M2'), (-3.779310, -3.283186, 'M3'), (3.584428, -1.848126, 'M4')]

    colors_bs = ['#1f77b4', '#2ca02c', '#17becf', '#9467bd', '#8c564b']
    colors_rs = ['#ff7f0e', '#d62728', '#bcbd22', '#e377c2', '#7f7f7f']

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for ax_idx, (ax, method_key, title_suffix, colors) in enumerate(zip(
        axes, ["Метод наилучшей пробы", "Случайный поиск с возвратом"],
        ["Метод наилучшей пробы", "Случайный поиск с возвратом"],
        [colors_bs, colors_rs]
    )):
        xx, yy = np.meshgrid(np.linspace(-5.5, 4.5, 250), np.linspace(-5, 6, 250))
        zz = np.array([f(np.array([xi, yi])) for xi, yi in zip(xx.flatten(), yy.flatten())]).reshape(xx.shape)
        ax.contour(xx, yy, zz, levels=np.logspace(-1, 4, 35), cmap='viridis', alpha=0.65)

        for pt_idx, point_res in enumerate(results):
            method_res = next((m for m in point_res["methods"] if m["method"] == method_key), None)
            if not method_res:
                continue

            hist = [np.array(h) for h in method_res["history"]]
            c = colors[pt_idx % len(colors)]
            label = f"x₀={point_res['initial']} → ({method_res['optimal_point'][0]:.2f},{method_res['optimal_point'][1]:.2f})"

            ax.plot([h[0] for h in hist], [h[1] for h in hist], 'o-',
                    color=c, linewidth=1.5, markersize=2, label=label, alpha=0.85)
            ax.plot(hist[0][0], hist[0][1], 'o', color=c, markersize=8, markeredgecolor='black', markeredgewidth=0.5)

        for mx, my, name in true_mins:
            ax.plot(mx, my, 'k*', markersize=14, markeredgewidth=2)
            ax.annotate(name, (mx, my), textcoords="offset points", xytext=(5, 5), fontsize=8, fontweight='bold')

        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.set_title(f'{title_suffix}: Траектории сходимости из 5 начальных точек\nФункция Химмельблау, ε=10⁻³')
        ax.legend(fontsize=7, loc='best', ncol=1)
        ax.grid(True, alpha=0.25)
        ax.set_aspect('equal')
        ax.set_xlim(-5.5, 4.5)
        ax.set_ylim(-5, 6)

    plt.tight_layout()
    plt.savefig('task4_trajectories.png', dpi=300, bbox_inches='tight')
    print('任务 4 轨迹图已保存：task4_trajectories.png')
    plt.close()


# ============================================================================
# 任务 5: 方法有效性分析结论
# ============================================================================

def run_task5_analysis(task3_results: List[dict], task4_results: List[dict]):
    """任务 5: 关于方法有效性和适用性的分析结论"""

    print("\n" + "=" * 120)
    print("任务 5: 方法有效性分析及其适用性")
    print("=" * 120)

    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              分 析 结 论                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  1. 最佳样本法 (Метод наилучшей пробы):                                     ║
║     ─────────────────────────────────────────────────────────────────────── ║
║     • 原理: 在当前点周围随机生成多个样本点，选择函数值最小的点作为下一步       ║
║     • 优点:                                                                  ║
║       - 不需要计算梯度                                                         ║
║       - 通过多样本采样有更好的全局探索能力                                     ║
║       - 实现简单                                                               ║
║     • 缺点:                                                                  ║
║       - 每次迭代需要多次函数计算 (样本数×迭代次数)                             ║
║       - 收敛速度较慢                                                           ║
║       - 样本数选择影响性能：太少则探索不足，太多则计算开销大                   ║
║     • 适用性: 适用于不可导或不连续函数；适合多峰函数的全局搜索初期阶段         ║
║                                                                              ║
║  2. 带返回的随机搜索 (Метод с возвратом при неудачном шаге):                ║
║     ─────────────────────────────────────────────────────────────────────── ║
║     • 原理: 沿随机方向试探，失败时尝试反方向，仍失败则返回原点并减小步长       ║
║     • 优点:                                                                  ║
║       - 不需要计算梯度                                                         ║
║       - 反方向试探增加了成功概率                                               ║
║       - 自适应步长调整                                                         ║
║       - 每次迭代函数计算次数较少 (最多 2 次)                                    ║
║     • 缺点:                                                                  ║
║       - 可能陷入局部最优                                                       ║
║       - 收敛速度依赖于步长参数的选择                                           ║
║       - 在平坦区域可能表现不佳                                                 ║
║     • 适用性: 适用于低维问题；对单峰函数效果较好；适合精度要求不高的场景       ║
║                                                                              ║
║  3. 两种方法的对比:                                                           ║
║     ─────────────────────────────────────────────────────────────────────── ║
║     • 最佳样本法在每次迭代中探索更多方向，但计算开销大                         ║
║     • 带返回的随机搜索更经济，但可能收敛较慢                                   ║
║     • 两种方法都不需要梯度信息，适用于黑盒优化问题                             ║
║                                                                              ║
║  4. Himmelblau 函数上的表现:                                                  ║
║     ─────────────────────────────────────────────────────────────────────── ║
║     • Himmelblau 函数有 4 个局部最小值，是多峰函数的典型测试案例               ║
║     • 随机搜索方法的结果强烈依赖于初始点                                       ║
║     • 由于随机性，不同运行可能收敛到不同的最小值                               ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

    # 定量比较
    print("=" * 120)
    print("定量比较 (实验结果)")
    print("=" * 120)

    for fr in task3_results:
        print(f"\n函数：{fr['function']}")
        print("-" * 100)
        for exp in fr["experiments"]:
            print(f"  ε={exp['tolerance']:.0e} | {exp['method']:<22} | "
                  f"迭代={exp['iterations']:>5d} | 计算 f={exp['function_evaluations']:>7d} | "
                  f"f*={exp['optimal_value']:>13.4e} | 误差={exp['error']:.2e}")

    print(f"\n{'='*120}")
    print("结论:")
    print("  对于二次函数，两种随机搜索方法都能找到近似最优解。")
    print("  最佳样本法通常迭代次数较少但每次迭代计算开销大；")
    print("  带返回的随机搜索每次迭代计算量少但可能需要更多迭代。")
    print("=" * 120)


# ============================================================================
# 主程序入口
# ============================================================================

def main():
    """运行所有任务"""

    print("\n" + "█" * 120)
    print("█" + " " * 118 + "█")
    print("█" + "  实验 5: 多维函数最小化 - 随机搜索方法".center(118) + "█")
    print("█" + "  变体 2: 最佳样本法 和 带返回的随机搜索".center(118) + "█")
    print("█" + " " * 118 + "█")
    print("█" * 120)

    # 任务 3
    print("\n▶ 执行 任务 3 (不同精度对比)...")
    task3_res = run_task3()
    plot_task3(task3_res)

    # 任务 4
    print("\n▶ 执行 任务 4 (Himmelblau 函数)...")
    task4_res = run_task4()
    plot_task4(task4_res)

    # 任务 5
    print("\n▶ 执行 任务 5 (分析结论)...")
    run_task5_analysis(task3_res, task4_res)

    print("\n✅ 所有任务完成！生成的文件:")
    print("   • task3_results.json  — 任务 3 结果数据")
    print("   • task3_*.png         — 任务 3 图表")
    print("   • task4_results.json  — 任务 4 结果数据")
    print("   • task4_trajectories.png — 任务 4 轨迹图")


if __name__ == "__main__":
    main()
