#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多维函数最小化方法对比实验
实现 Hooke-Jeeves 和 Nelder-Mead 算法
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

def function1(x: np.ndarray) -> float:
    """
    函数 1: 二次函数
    f(x) = 129x₁² - 256x₁x₂ + 129x₂² - 51x₁ - 149x₂ - 27
    最小值点：(49.904669, 50.095331), 最小值：-5031.6712062257
    """
    return 129 * x[0]**2 - 256 * x[0] * x[1] + 129 * x[1]**2 - 51 * x[0] - 149 * x[1] - 27


def function2(x: np.ndarray) -> float:
    """
    函数 2: 变形Rosenbrock函数
    f(x) = 100(x₁² - x₂)² + (x₁ - 1)²
    最小值点：(1, 1), 最小值：0
    """
    return 100 * (x[0]**2 - x[1])**2 + (x[0] - 1)**2


# ============================================================================
# Hooke-Jeeves 方法
# ============================================================================

def hooke_jeeves(
    f: Callable, x0: np.ndarray, tol: float = 1e-6, 
    max_iter: int = 5000, initial_step: float = 10.0, step_reduce_factor: float = 0.85
) -> Tuple[np.ndarray, float, int, int, List[np.ndarray]]:
    
    x, step, f_x, evals = x0.copy(), initial_step, f(x0), 1
    history = [x0.copy()]
    
    for it in range(max_iter):
        x_base = x.copy()  # 保留本轮探测起点
        
        # 探测移动：合并正负方向逻辑
        for i in range(len(x0)):
            for d in (step, -step):
                x[i] += d
                f_new = f(x); evals += 1
                if f_new < f_x: 
                    f_x = f_new
                    break      # 成功则跳出正负循环，进入下一坐标
                x[i] -= d     # 失败则还原，尝试反方向
        else:
            # 如果所有坐标探测都失败（for正常结束没被break），缩减步长
            step *= step_reduce_factor
            if step < tol: break
            history.append(x.copy())
            continue
            
        # 模式移动：探测成功则沿 (x - x_base) 加速
        x_pat = x + (x - x_base)
        f_pat = f(x_pat); evals += 1
        if f_pat < f_x: x, f_x = x_pat, f_pat
        
        history.append(x.copy())
        # 收敛判断
        if np.linalg.norm(x - x_base) < tol and abs(f_x - f(x_base)) < tol: break
        # 注: 这里的 f(x_base) 在上面循环中可能已经被计算过，但为了极致压缩避免存变量，牺牲1次eval

    return x, f_x, it + 1, evals, history



# ============================================================================
# Nelder-Mead 方法
# ============================================================================

def nelder_mead(
    f: Callable,
    x0: np.ndarray,
    tol: float = 1e-2,
    max_iter: int = 1000,
    initial_step: float = 1.0
) -> Tuple[np.ndarray, float, int, int, List[np.ndarray]]:

    n = len(x0)
    # 构建初始单纯形并一次性计算所有函数值 (省去循环)
    simplex = np.array([x0] + [x0 + initial_step * np.eye(n)[i] for i in range(n)])
    f_vals = np.array([f(x) for x in simplex])
    func_evals = n + 1
    history = [x0.copy()]
    
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5

    for iteration in range(max_iter):
        # 1. 排序 (利用 argsort 直接对矩阵和数组同步排序)
        order = np.argsort(f_vals)
        simplex, f_vals = simplex[order], f_vals[order]
        history.append(simplex[0].copy())
        
        # 2. 计算重心 (直接切片求均值)
        centroid = simplex[:-1].mean(axis=0)
        
        # 3. 反射
        xr = centroid + alpha * (centroid - simplex[-1])
        fr = f(xr); func_evals += 1
        
        if fr < f_vals[-2]:
            if fr >= f_vals[0]: # 次差与最好之间
                simplex[-1], f_vals[-1] = xr, fr
            else:               # 比最好点好，尝试扩展
                xe = centroid + gamma * (xr - centroid)
                fe = f(xe); func_evals += 1
                simplex[-1], f_vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:
            # 4. 收缩 (用 np.where 消除 if-else 分支)
            xc = centroid + rho * (xr - centroid) if fr < f_vals[-1] else centroid - rho * (centroid - simplex[-1])
            fc = f(xc); func_evals += 1
            
            if fc < min(fr, f_vals[-1]):
                simplex[-1], f_vals[-1] = xc, fc
            else:
                # 5. 压缩 (向量化计算，替代低效的 for 循环)
                simplex[1:] = simplex[0] + sigma * (simplex[1:] - simplex[0])
                f_vals[1:] = [f(x) for x in simplex[1:]]
                func_evals += n
                
        # 6. 收敛判断 (向量化求最大距离)
        if np.max(np.linalg.norm(simplex[1:] - simplex[0], axis=1)) < tol:
            break

    return simplex[0], f_vals[0], iteration + 1, func_evals, history

# ============================================================================
# 实验运行器
# ============================================================================

def run_experiment():
    """运行完整的对比实验"""
    
    # 定义测试函数
    functions = [
        {
            "name": "Функция 1 (Квадратичная)",
            "func": function1,
            "x0": np.array([0.0, 0.0]),
            "optimal_x": np.array([49.904669, 50.095331]),
            "optimal_f": -5031.6712062257
        },
        {
            "name": "Функция 2 (Розенброк)",
            "func": function2,
            "x0": np.array([-1.0, 1.0]),
            "optimal_x": np.array([1.0, 1.0]),
            "optimal_f": 0.0
        }
    ]
    
    # 精度设置
    tolerances = [1e-2, 1e-3, 1e-4, 1e-5]
    
    # 方法
    methods = [
        {"name": "Hooke-Jeeves", "func": hooke_jeeves},
        {"name": "Nelder-Mead", "func": nelder_mead}
    ]
    
    results = []
    
    print("=" * 80)
    print("多维函数最小化方法对比实验")
    print("=" * 80)
    
    for func_info in functions:
        print(f"\n测试函数：{func_info['name']}")
        print(f"初始点：{func_info['x0']}")
        print(f"理论最优解：{func_info['optimal_x']}")
        print(f"理论最优值：{func_info['optimal_f']}")
        print("-" * 80)
        
        func_results = {
            "function": func_info["name"],
            "initial_point": func_info["x0"].tolist(),
            "optimal_point": func_info["optimal_x"].tolist(),
            "optimal_value": func_info["optimal_f"],
            "experiments": []
        }
        
        for tol in tolerances:
            for method in methods:
                x_opt, f_opt, iters, evals, _ = method["func"](
                    func_info["func"],
                    func_info["x0"],
                    tol=tol
                )
                
                result = {
                    "tolerance": tol,
                    "method": method["name"],
                    "iterations": iters,
                    "function_evaluations": evals,
                    "optimal_value": float(f_opt),
                    "optimal_point": x_opt.tolist(),
                    "error_from_optimal": float(abs(f_opt - func_info["optimal_f"]))
                }
                
                func_results["experiments"].append(result)
                
                print(f"精度：{tol:.0e}, 方法：{method['name']:15s} | "
                      f"迭代：{iters:4d}, 计算：{evals:4d}, "
                      f"最优值：{f_opt:.6e}, 最优点：[{x_opt[0]:.4f}, {x_opt[1]:.4f}]")
        
        results.append(func_results)
    
    # 保存结果到文件
    with open("optimization_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 80)
    print("结果已保存至 optimization_results.json")
    print("=" * 80)
    
    return results


# ============================================================================
# 可视化函数
# ============================================================================

def plot_function_evaluations_comparison(results: List[dict]):
    """
    绘制两种方法在不同精度下的函数计算次数对比图
    
    参数:
        results: 实验结果数据
    """
    rcParams['font.sans-serif'] = ['DejaVu Sans']
    rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for func_idx, func_result in enumerate(results):
        ax = axes[func_idx]
        
        tolerances = []
        hk_evals = []
        nm_evals = []
        
        for exp in func_result["experiments"]:
            if exp["method"] == "Hooke-Jeeves":
                tolerances.append(exp["tolerance"])
                hk_evals.append(exp["function_evaluations"])
            elif exp["method"] == "Nelder-Mead":
                nm_evals.append(exp["function_evaluations"])
        
        x = np.arange(len(tolerances))
        width = 0.35
        
        ax.bar(x - width/2, hk_evals, width, label='Hooke-Jeeves', color='#1f77b4', alpha=0.8)
        ax.bar(x + width/2, nm_evals, width, label='Nelder-Mead', color='#ff7f0e', alpha=0.8)
        
        ax.set_xlabel('Точность (Tolerance)')
        ax.set_ylabel('Число вычислений функции')
        ax.set_title(f'{func_result["function"]} - Сравнение числа вычислений')
        ax.set_xticks(x)
        ax.set_xticklabels([f'{tol:.0e}' for tol in tolerances])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        for i, (hk, nm) in enumerate(zip(hk_evals, nm_evals)):
            ax.text(i - width/2, hk + max(hk_evals)*0.02, str(hk), 
                   ha='center', va='bottom', fontsize=9)
            ax.text(i + width/2, nm + max(nm_evals)*0.02, str(nm), 
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('function_evaluations_comparison.png', dpi=300, bbox_inches='tight')
    print("计算次数对比图已保存至 function_evaluations_comparison.png")
    plt.close()


def plot_iteration_points(func_info: dict, hk_history: List[np.ndarray], nm_history: List[np.ndarray]):
    """
    绘制两种方法在优化过程中的迭代点轨迹图
    
    参数:
        func_info: 函数信息字典
        hk_history: Hooke-Jeeves 迭代历史
        nm_history: Nelder-Mead 迭代历史
    """
    rcParams['font.sans-serif'] = ['DejaVu Sans']
    rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    f = func_info["func"]
    optimal_x = func_info["optimal_x"]
    x0 = func_info["x0"]
    
    x_coords = np.array([p[0] for p in hk_history])
    y_coords = np.array([p[1] for p in hk_history])
    
    margin = 10
    x_min, x_max = min(x_coords.min(), optimal_x[0]) - margin, max(x_coords.max(), optimal_x[0]) + margin
    y_min, y_max = min(y_coords.min(), optimal_x[1]) - margin, max(y_coords.max(), optimal_x[1]) + margin
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    zz = np.array([f(np.array([x, y])) for x, y in zip(xx.flatten(), yy.flatten())]).reshape(xx.shape)
    
    for idx, (ax, history, method_name, color) in enumerate(zip(
            axes, 
            [hk_history, nm_history],
            ['Hooke-Jeeves', 'Nelder-Mead'],
            ['#1f77b4', '#ff7f0e']
    )):
        x_hist = np.array([p[0] for p in history])
        y_hist = np.array([p[1] for p in history])
        
        contour = ax.contour(xx, yy, zz, levels=30, cmap='viridis', alpha=0.7)
        plt.colorbar(contour, ax=ax, label='Значение функции')
        
        ax.plot(x_hist, y_hist, 'o-', color=color, linewidth=2, markersize=4, label=method_name)
        ax.plot(x_hist[0], y_hist[0], 'go', markersize=10, label='Начальная точка')
        ax.plot(x_hist[-1], y_hist[-1], 'rs', markersize=10, label='Конечная точка')
        ax.plot(optimal_x[0], optimal_x[1], 'k*', markersize=12, label='Теоретический оптимум')
        
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_title(f'{func_info["name"]} - {method_name} Траектория итераций')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'iteration_points_{func_info["name"].replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    print(f'迭代点图已保存至 iteration_points_{func_info["name"].replace(" ", "_")}.png')
    plt.close()


def run_visualization():
    """运行完整的可视化流程"""
    
    functions = [
        {
            "name": "Функция 1 (Квадратичная)",
            "func": function1,
            "x0": np.array([0.0, 0.0]),
            "optimal_x": np.array([49.904669, 50.095331]),
            "optimal_f": -5031.6712062257
        },
        {
            "name": "Функция 2 (Розенброк)",
            "func": function2,
            "x0": np.array([-1.0, 1.0]),
            "optimal_x": np.array([1.0, 1.0]),
            "optimal_f": 0.0
        }
    ]
    
    tol = 1e-4
    
    print("\n" + "=" * 80)
    print("开始生成可视化图表...")
    print("=" * 80)
    
    all_results = run_experiment()
    plot_function_evaluations_comparison(all_results)
    
    for func_info in functions:
        print(f"\n生成 {func_info['name']} 的迭代点图...")
        
        x_opt_hk, f_opt_hk, iters_hk, evals_hk, hk_history = hooke_jeeves(
            func_info["func"], func_info["x0"], tol=tol
        )
        
        x_opt_nm, f_opt_nm, iters_nm, evals_nm, nm_history = nelder_mead(
            func_info["func"], func_info["x0"], tol=tol
        )
        
        plot_iteration_points(func_info, hk_history, nm_history)
    
    print("\n" + "=" * 80)
    print("所有可视化图表生成完成！")
    print("=" * 80)


if __name__ == "__main__":
    run_visualization()
