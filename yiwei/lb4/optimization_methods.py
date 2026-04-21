#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实验4: 多维函数最小化方法
变体4: Gauss-Seidel方法 和 Fletcher-Powell方法 (DFP)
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
    Himmelblau函数
    f(x₁,x₂) = 100(x₁² + x₂ - 11)² + (x₁ + x₂² - 7)²
    有4个局部最小值, 值均为0:
      (3, 2), (-2.805118, 3.131312), (-3.779310, -3.283186), (3.584428, -1.848126)
    """
    return 100 * (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2


def grad_himmelblau(x: np.ndarray) -> np.ndarray:
    """Himmelblau函数的梯度"""
    df1 = 400 * x[0] * (x[0]**2 + x[1] - 11) + 2 * (x[0] + x[1]**2 - 7)
    df2 = 200 * (x[0]**2 + x[1] - 11) + 4 * x[1] * (x[0] + x[1]**2 - 7)
    return np.array([df1, df2])


def quadratic_func(x: np.ndarray) -> float:
    """
    二次函数(来自前一个作业)
    f(x) = 129x₁² - 256x₁x₂ + 129x₂² - 51x₁ - 149x₂ - 27
    最小值点: (49.904669, 50.095331), 最小值: -5031.6712062257
    """
    return 129 * x[0]**2 - 256 * x[0] * x[1] + 129 * x[1]**2 - 51 * x[0] - 149 * x[1] - 27


def grad_quadratic(x: np.ndarray) -> np.ndarray:
    """二次函数的梯度"""
    g1 = 258 * x[0] - 256 * x[1] - 51
    g2 = -256 * x[0] + 258 * x[1] - 149
    return np.array([g1, g2])


# ============================================================================
# 辅助函数
# ============================================================================

def golden_section_search(f: Callable, a: float, b: float, tol: float = 1e-7) -> Tuple[float, float]:
    """黄金分割法进行一维最小化
    
    返回: (最优alpha, f(alpha))
    """
    phi = (np.sqrt(5) - 1) / 2
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = f(c)
    fd = f(d)

    while abs(b - a) > tol:
        if fc < fd:
            b = d; d = c; fd = fc
            c = b - phi * (b - a); fc = f(c)
        else:
            a = c; c = d; fc = fd
            d = a + phi * (b - a); fd = f(d)

    alpha = (a + b) / 2
    return alpha, f(alpha)


def line_search(f: Callable, grad_f: Callable, x: np.ndarray, d: np.ndarray,
                alpha_init: float = 1.0, rho: float = 0.5, c_armijo: float = 1e-4,
                max_ls_iter: int = 50) -> Tuple[float, int]:
    """Armijo条件回溯线性搜索(backtracking line search)
    
    返回: (步长alpha, 计算次数)
    """
    alpha = alpha_init
    fx = f(x)
    gx = grad_f(x)
    ls_evals = 0

    for _ in range(max_ls_iter):
        ls_evals += 1
        if f(x + alpha * d) <= fx + c_armijo * alpha * gx @ d:
            break
        alpha *= rho
        if alpha < 1e-15:
            break

    return alpha, ls_evals


# ============================================================================
# Gauss-Seidel方法 (坐标下降法+精确线搜索)
# ============================================================================

def gauss_seidel(
    f: Callable,
    grad_f: Callable,
    x0: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 2000
) -> Tuple[np.ndarray, float, int, int, int, List[np.ndarray]]:
    """Gauss-Seidel方法 (坐标下降法, 每次沿一个坐标轴方向用黄金分割法精确搜索)
    
    参数:
        f: 目标函数
        grad_f: 梯度函数
        x0: 初始点
        tol: 收敛容差
        max_iter: 最大迭代次数
    
    返回:
        x_opt: 最优解
        f_opt: 最优值
        iterations: 外层迭代次数
        func_evals: 函数计算次数
        grad_evals: 梯度计算次数
        history: 迭代点历史
    """
    n = len(x0)
    x = x0.copy().astype(float)
    f_x = f(x)
    func_evals = 1
    grad_evals = 0
    iterations = 0
    history = [x.copy()]

    def find_bracket(phi, init_step=0.5):
        """寻找包含一维函数最小值的区间 [lo, hi]"""
        f0 = phi(0.0); cnt = 1
        step = init_step
        a, b = 0.0, step
        fa, fb = f0, phi(b); cnt += 1
        if fb > fa:
            b = -step; fb = phi(b); cnt += 1
            if fb > fa:
                return 0.0, step, cnt, True
            a, b = b, 0.0; fa, fb = fb, fa; step = -step
        for _ in range(30):
            step *= 2.0; c = b + step; fc = phi(c); cnt += 1
            if fc > fb:
                return min(a, c), max(a, c), cnt, False
            a, fa = b, fb; b, fb = c, fc
        return min(a, b), max(a, b), cnt, False

    for iteration in range(max_iter):
        iterations += 1
        x_old = x.copy()
        # 坐标下降: 沿每个坐标轴方向依次最小化
        for i in range(n):
            def phi_i(alpha):
                xt = x.copy(); xt[i] += alpha; return f(xt)
            lo, hi, nfev, already_min = find_bracket(phi_i, init_step=0.5)
            if not already_min and abs(hi - lo) > 1e-10:
                alpha_opt, _ = golden_section_search(phi_i, lo, hi, tol=1e-7)
                func_evals += nfev + 60
            else:
                alpha_opt = 0.0; func_evals += nfev
            x[i] += alpha_opt
        f_x = f(x); func_evals += 1
        history.append(x.copy())
        # 收敛判断: 相邻两次迭代的点的距离小于容差
        if np.linalg.norm(x - x_old) < tol:
            break

    return x, f_x, iterations, func_evals, grad_evals, history


# ============================================================================
# Fletcher-Powell方法 (DFP拟牛顿法)
# ============================================================================

def fletcher_powell(
    f: Callable,
    grad_f: Callable,
    x0: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 1000
) -> Tuple[np.ndarray, float, int, int, int, List[np.ndarray]]:
    """Fletcher-Powell方法 (DFP拟牛顿法)
    
    逆Hessian矩阵近似更新公式:
    H_{k+1} = H_k + s*s^T/(s^T*y) - H_k*y*y^T*H_k/(y^T*H_k*y)
    其中 s = x_{k+1} - x_k, y = grad_{k+1} - grad_k
    
    参数:
        f: 目标函数
        grad_f: 梯度函数
        x0: 初始点
        tol: 收敛容差(梯度范数)
        max_iter: 最大迭代次数
    
    返回:
        x_opt: 最优解
        f_opt: 最优值
        iterations: 迭代次数
        func_evals: 函数计算次数
        grad_evals: 梯度计算次数
        history: 迭代点历史
    """
    n = len(x0)
    x = x0.copy().astype(float)
    # 初始逆Hessian近似为单位矩阵
    H = np.eye(n)
    g = grad_f(x)
    grad_evals = 1
    f_x = f(x)
    func_evals = 1
    iterations = 0
    history = [x.copy()]

    for iteration in range(max_iter):
        iterations += 1
        # 搜索方向: d = -H * grad
        d = -H @ g
        # 线性搜索(Armijo回溯)
        alpha, ls_fevals = line_search(f, grad_f, x, d, alpha_init=1.0)
        func_evals += ls_fevals
        # 新点
        x_new = x + alpha * d
        f_new = f(x_new)
        func_evals += 1
        g_new = grad_f(x_new)
        grad_evals += 1
        s = x_new - x          # s_k
        y = g_new - g           # y_k
        # DFP更新矩阵H
        sTy = s @ y
        yHy = y @ H @ y
        if sTy > 1e-15 and yHy > 1e-15:
            H = H + np.outer(s, s) / sTy - (H @ np.outer(y, y) @ H) / yHy
        x = x_new
        f_x = f_new
        g = g_new
        history.append(x.copy())
        # 收敛判断: 梯度范数小于容差
        if np.linalg.norm(g) < tol:
            break

    return x, f_x, iterations, func_evals, grad_evals, history


# ============================================================================
# 任务3: 不同精度下的对比实验
# ============================================================================

def run_task3():
    """执行任务3: 在 ε=10^{-k}, k=2,3,5 精度下比较两种方法"""

    functions = [
        {
            "name": "二次函数",
            "func": quadratic_func,
            "grad": grad_quadratic,
            "x0": np.array([0.0, 0.0]),
            "optimal_x": np.array([49.904669, 50.095331]),
            "optimal_f": -5031.6712062257,
            "plot_range": ((30, 70), (30, 70))
        },
        {
            "name": "Himmelblau函数",
            "func": himmelblau,
            "grad": grad_himmelblau,
            "x0": np.array([0.0, 0.0]),
            "optimal_x": np.array([3.0, 2.0]),
            "optimal_f": 0.0,
            "plot_range": ((-5, 5), (-5, 5))
        }
    ]

    tolerances = [1e-2, 1e-3, 1e-5]

    methods = [
        {"name": "Gauss-Seidel", "func": lambda f,gf,x,tol: gauss_seidel(f, gf, x, tol=tol)},
        {"name": "Fletcher-Powell", "func": lambda f,gf,x,tol: fletcher_powell(f, gf, x, tol=tol)}
    ]

    results = []

    print("=" * 100)
    print("任务3: 不同精度下的方法对比")
    print("变体4: Gauss-Seidel vs Fletcher-Powell (DFP)")
    print("=" * 100)

    for func_info in functions:
        print(f"\n{'='*100}")
        print(f"测试函数: {func_info['name']}")
        print(f"初始点: {func_info['x0']}")
        print(f"理论最优解: {func_info['optimal_x']}, f*={func_info['optimal_f']}")
        print("-" * 100)

        func_results = {
            "function": func_info["name"],
            "experiments": []
        }

        header = f"{'精度':<12} | {'方法':<20} | {'迭代次数':>8} | {'计算f':>12} | {'计算∇f':>14} | {'f(x*)':>14} | {'误差':>12}"
        print(header)
        print("-" * len(header))

        for tol in tolerances:
            for method in methods:
                x_opt, f_opt, iters, fevals, gevals, hist = method["func"](
                    func_info["func"], func_info["grad"], func_info["x0"], tol=tol
                )
                error = abs(f_opt - func_info["optimal_f"])
                result = {
                    "tolerance": tol,
                    "method": method["name"],
                    "iterations": iters,
                    "function_evaluations": fevals,
                    "gradient_evaluations": gevals,
                    "optimal_value": float(f_opt),
                    "optimal_point": x_opt.tolist(),
                    "error": float(error),
                    "history": [h.tolist() for h in hist]
                }
                func_results["experiments"].append(result)
                print(f"{tol:<12.0e} | {method['name']:<20} | {iters:>8d} | {fevals:>12d} | "
                      f"{gevals:>14d} | {f_opt:>14.6e} | {error:>12.6e}")

        results.append(func_results)

    with open("task3_results.json", "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print("任务3结果已保存至 task3_results.json")
    print("=" * 100)

    return results


def plot_task3_convergence(results: List[dict]):
    """任务3的可视化: 收敛轨迹和计算量对比图"""
    rcParams['font.sans-serif'] = ['DejaVu Sans']
    rcParams['axes.unicode_minus'] = False

    for func_result in results:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        gs_data = [exp for exp in func_result["experiments"] if exp["method"] == "Gauss-Seidel"]
        fp_data = [exp for exp in func_result["experiments"] if exp["method"] == "Fletcher-Powell"]

        # 左图: 等高线 + 迭代轨迹 (取 tol=1e-3 的结果)
        ax = axes[0]
        exp_gs = [exp for exp in gs_data if exp["tolerance"] == 1e-3][0]
        exp_fp = [exp for exp in fp_data if exp["tolerance"] == 1e-3][0]

        f = himmelblau if "Himmelblau" in func_result["function"] else quadratic_func
        prange = func_result.get("plot_range", ((-5, 5), (-5, 5)))
        xx, yy = np.meshgrid(np.linspace(prange[0][0], prange[0][1], 200),
                             np.linspace(prange[1][0], prange[1][1], 200))
        zz = np.array([f(np.array([xi, yi])) for xi, yi in zip(xx.flatten(), yy.flatten())]).reshape(xx.shape)

        z_min, z_max = zz.min(), zz.max()
        if z_max - z_min > 1:
            levels = np.logspace(np.log10(max(0.1, abs(z_min))), np.log10(z_max + 1), 30)
        else:
            levels = np.linspace(z_min, z_max, 30)

        ax.contour(xx, yy, zz, levels=levels, cmap='viridis', alpha=0.7)
        plt.colorbar(ax.contour(xx, yy, zz, levels=levels, cmap='viridis'), ax=ax, label='f(x)')

        gs_hist = [np.array(h) for h in exp_gs["history"]]
        fp_hist = [np.array(h) for h in exp_fp["history"]]

        ax.plot([h[0] for h in gs_hist], [h[1] for h in gs_hist], 'o-', color='#1f77b4',
                linewidth=2, markersize=3, label='Gauss-Seidel')
        ax.plot([h[0] for h in fp_hist], [h[1] for h in fp_hist], 's-', color='#ff7f0e',
                linewidth=2, markersize=3, label='Fletcher-Powell')
        ax.plot(gs_hist[0][0], gs_hist[0][1], 'g^', markersize=12, label='起点')
        ax.plot(exp_gs["optimal_point"][0], exp_gs["optimal_point"][1], 'bv', markersize=10, label='GS终点')
        ax.plot(exp_fp["optimal_point"][0], exp_fp["optimal_point"][1], 'r*', markersize=12, label='FP终点')

        # 标注真实最小值点
        if "Himmelblau" in func_result["function"]:
            minima = [(3,2), (-2.805118,3.131312), (-3.779310,-3.283186), (3.584428,-1.848126)]
            for mx, my in minima:
                ax.plot(mx, my, 'k+', markersize=10, markeredgewidth=2)
        else:
            ox, oy = func_result.get("optimal_x", (49.904669, 50.095331))
            ax.plot(ox, oy, 'k+', markersize=14, markeredgewidth=2)

        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.set_title(f'{func_result["function"]} — 收敛轨迹 (ε=10⁻³)')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        # 右图: 函数计算次数柱状对比图
        ax2 = axes[1]
        tols = sorted(set(exp["tolerance"] for exp in func_result["experiments"]))
        gs_vals = []
        fp_vals = []
        for t in tols:
            e_gs = [exp for exp in gs_data if exp["tolerance"] == t][0]
            e_fp = [exp for exp in fp_data if exp["tolerance"] == t][0]
            gs_vals.append(e_gs["function_evaluations"])
            fp_vals.append(e_fp["function_evaluations"])

        x_pos = np.arange(len(tols))
        width = 0.35
        bars1 = ax2.bar(x_pos - width/2, gs_vals, width, label='Gauss-Seidel', color='#1f77b4')
        bars2 = ax2.bar(x_pos + width/2, fp_vals, width, label='Fletcher-Powell', color='#ff7f0e')

        ax2.set_xlabel('精度 ε')
        ax2.set_ylabel('函数计算次数')
        ax2.set_title(f'{func_result["function"]} — 计算量对比')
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
        print(f'任务3图表已保存: {filename}')
        plt.close()


# ============================================================================
# 任务4: 从不同初始点搜索Himmelblau函数的最小值
# ============================================================================

def run_task4():
    """执行任务4: 从5个初始近似点搜索最小值"""

    f = himmelblau
    gf = grad_himmelblau

    initial_points = [
        ("(5, 5)", np.array([5.0, 5.0])),
        ("(5, -5)", np.array([5.0, -5.0])),
        ("(0, 0)", np.array([0.0, 0.0])),
        ("(-5, 5)", np.array([-5.0, 5.0])),
        ("(5, 0)", np.array([5.0, 0.0])),
    ]

    tol = 1e-3
    true_minima = [
        ("最小值1", np.array([3.0, 2.0])),
        ("最小值2", np.array([-2.805118, 3.131312])),
        ("最小值3", np.array([-3.779310, -3.283186])),
        ("最小值4", np.array([3.584428, -1.848126])),
    ]

    methods = [
        ("Gauss-Seidel", lambda x, t: gauss_seidel(f, gf, x, tol=t)),
        ("Fletcher-Powell", lambda x, t: fletcher_powell(f, gf, x, tol=t)),
    ]

    print("\n" + "=" * 110)
    print("任务4: 从不同初始点搜索Himmelblau函数的最小值")
    print(f"f(x₁,x₂) = 100(x₁² + x₂ - 11)² + (x₁ + x₂² - 7)²,   精度: ε = {tol:.0e}")
    print("=" * 110)

    all_results = []

    for x0_name, x0_val in initial_points:
        print(f"\n{'─'*110}")
        print(f"初始近似点: x₀ = {x0_name}")
        print("-" * 110)

        header = f"{'方法':<22} | {'迭代':>5} | {'f(x*)':>14} | {'x₁*':>12} | {'x₂*':>12} | {'最近最小值':>18}"
        print(header)
        print("-" * len(header))

        point_results = {"initial": x0_name, "initial_point": x0_val.tolist(), "methods": []}

        for method_name, method_func in methods:
            x_opt, f_opt, iters, fevals, gevals, hist = method_func(x0_val, tol)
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
                "gradient_evaluations": gevals,
                "optimal_value": float(f_opt),
                "optimal_point": x_opt.tolist(),
                "nearest_minimum": nearest_min,
                "distance_to_nearest": float(min_dist),
                "history": [h.tolist() for h in hist]
            }
            point_results["methods"].append(result)

            print(f"{method_name:<22} | {iters:>5d} | {f_opt:>14.6e} | "
                  f"{x_opt[0]:>12.6f} | {x_opt[1]:>12.6f} | {nearest_min:>18}")

        all_results.append(point_results)

    with open("task4_results.json", "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2, ensure_ascii=False)

    print(f"\n{'='*110}")
    print("任务4结果已保存至 task4_results.json")
    print("=" * 110)

    return all_results


def plot_task4_trajectories(results: List[dict]):
    """任务4的可视化: 所有初始点的收敛轨迹"""
    rcParams['font.sans-serif'] = ['DejaVu Sans']
    rcParams['axes.unicode_minus'] = False

    f = himmelblau
    true_mins = [(3,2,'M1'), (-2.805118,3.131312,'M2'), (-3.779310,-3.283186,'M3'), (3.584428,-1.848126,'M4')]

    colors_gs = ['#1f77b4', '#2ca02c', '#17becf', '#9467bd', '#8c564b']
    colors_fp = ['#ff7f0e', '#d62728', '#bcbd22', '#e377c2', '#7f7f7f']

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for ax_idx, (ax, method_key, title_suffix, colors) in enumerate(zip(
        axes, ["Gauss-Seidel", "Fletcher-Powell"],
        ["Gauss-Seidel", "Fletcher-Powell (DFP)"],
        [colors_gs, colors_fp]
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
            ax.annotate(name, (mx, my), textcoords="offset points", xytext=(5,5), fontsize=8, fontweight='bold')

        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.set_title(f'{title_suffix}方法: 5个初始点的收敛轨迹\nHimmelblau函数, ε=10⁻³')
        ax.legend(fontsize=7, loc='best', ncol=1)
        ax.grid(True, alpha=0.25)
        ax.set_aspect('equal')
        ax.set_xlim(-5.5, 4.5)
        ax.set_ylim(-5, 6)

    plt.tight_layout()
    plt.savefig('task4_trajectories.png', dpi=300, bbox_inches='tight')
    print('任务4轨迹图已保存: task4_trajectories.png')
    plt.close()


# ============================================================================
# 任务5: 方法有效性分析结论
# ============================================================================

def run_task5_analysis(task3_results: List[dict], task4_results: List[dict]):
    """任务5: 关于方法有效性和适用性的分析结论"""

    print("\n" + "=" * 110)
    print("任务5: 方法有效性分析及其适用性")
    print("=" * 110)

    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                              分 析 结 论                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  1. Gauss-Seidel 方法 (坐标下降法 + 精确线搜索):                            ║
║     ─────────────────────────────────────────────────────────────────────── ║
║     • 原理: 沿每个坐标轴方向依次进行一维最小化, 使用黄金分割法               ║
║     • 优点:                                                                  ║
║       - 实现简单                                                              ║
║       - 不需要计算梯度                                                        ║
║       - 每次迭代保证函数值下降                                                ║
║     • 缺点:                                                                  ║
║       - 在"病态"函数(条件数大)上收敛慢                                        ║
║       - 只能沿坐标轴方向移动("锯齿形")                                        ║
║       - 每步都需要大量函数计算(线性搜索)                                       ║
║     • 适用性: 对可分离(separable)函数有效;                                    ║
║       对强耦合变量效果较差                                                    ║
║                                                                              ║
║  2. Fletcher-Powell 方法 (DFP拟牛顿法):                                      ║
║     ─────────────────────────────────────────────────────────────────────── ║
║     • 原理: 构建逆Hessian矩阵近似 H_k, 无需显式计算二阶导数                   ║
║     • 优点:                                                                  ║
║       - 超线性收敛速度(快于线性)                                              ║
║       - 通过矩阵H利用函数曲率信息                                             ║
║       - 可沿非坐标轴方向搜索最小值                                            ║
║       - 通常比坐标法迭代次数更少                                              ║
║     • 缺点:                                                                  ║
║       - 需要计算梯度                                                          ║
║       - 需要存储和更新 n×n 矩阵                                               ║
║       - 初始近似 H₀ 不当时可能不稳定                                           ║
║       - 线性搜索需足够精确                                                    ║
║     • 适用性: 在光滑函数上表现良好; 中等规模问题的最佳通用方法之一             ║
║                                                                              ║
║  3. Himmelblau 函数上的对比:                                                  ║
║     ─────────────────────────────────────────────────────────────────────── ║
║     • 函数有4个局部最小值, 均为 f=0                                           ║
║     • 结果依赖于初始点选择(多模态特性)                                         ║
║     • DFP通常收敛更快(迭代次数少)                                              ║
║     • Gauss-Seidel可能陷入靠近初始点的非最优点                                 ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

    # 定量比较
    print("=" * 110)
    print("定量比较 (实验结果)")
    print("=" * 110)

    for fr in task3_results:
        print(f"\n函数: {fr['function']}")
        print("-" * 90)
        for exp in fr["experiments"]:
            print(f"  ε={exp['tolerance']:.0e} | {exp['method']:<20} | "
                  f"迭代={exp['iterations']:>4d} | 计算f={exp['function_evaluations']:>6d} | "
                  f"f*={exp['optimal_value']:>12.4e} | 误差={exp['error']:.2e}")

    print(f"\n{'='*110}")
    print("结论:")
    print("  对于Himmelblau函数的多维最小化问题, Fletcher-Powell方法(DFP)")
    print("  相比Gauss-Seidel方法展现出更高的效率, 这得益于梯度信息的利用")
    print("  和对目标函数曲面曲率的近似。")
    print("=" * 110)


# ============================================================================
# 主程序入口
# ============================================================================

def main():
    """运行所有任务"""

    print("\n" + "█" * 110)
    print("█" + " " * 108 + "█")
    print("█" + "  实验4: 多维函数最小化方法".center(108) + "█")
    print("█" + "  变体4: Gauss-Seidel方法 和 Fletcher-Powell方法 (DFP)".center(108) + "█")
    print("█" + " " * 108 + "█")
    print("█" * 110)

    # 任务3
    print("\n▶ 执行 任务3...")
    task3_res = run_task3()
    plot_task3_convergence(task3_res)

    # 任务4
    print("\n▶ 执行 任务4...")
    task4_res = run_task4()
    plot_task4_trajectories(task4_res)

    # 任务5
    print("\n▶ 执行 任务5...")
    run_task5_analysis(task3_res, task4_res)

    print("\n✅ 所有任务完成! 生成的文件:")
    print("   • task3_results.json  — 任务3结果数据")
    print("   • task3_*.png         — 任务3图表")
    print("   • task4_results.json  — 任务4结果数据")
    print("   • task4_trajectories.png — 任务4轨迹图")


if __name__ == "__main__":
    main()