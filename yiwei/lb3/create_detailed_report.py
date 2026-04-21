#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成完整的实验报告（包含详细分析）
"""

import zipfile
from datetime import datetime


def create_detailed_report():
    """创建详细的实验报告"""
    
    filename = '多维最小化方法实验报告_详细分析版.docx'
    date_str = datetime.now().strftime('%Y年%m月%d日')
    
    # 函数 1 结果
    func1_results = {
        '1e-2': {
            'Hooke-Jeeves': {'iter': 78, 'evals': 249, 'fun': '-5.03e+03', 'x': '[49.56, 49.75]'},
            'Nelder-Mead': {'iter': 49, 'evals': 96, 'fun': '-5.03e+03', 'x': '[49.90, 50.09]'}
        },
        '1e-3': {
            'Hooke-Jeeves': {'iter': 115, 'evals': 367, 'fun': '-5.03e+03', 'x': '[49.88, 50.07]'},
            'Nelder-Mead': {'iter': 52, 'evals': 102, 'fun': '-5.03e+03', 'x': '[49.90, 50.09]'}
        },
        '1e-4': {
            'Hooke-Jeeves': {'iter': 151, 'evals': 484, 'fun': '-5.03e+03', 'x': '[49.90, 50.09]'},
            'Nelder-Mead': {'iter': 56, 'evals': 110, 'fun': '-5.03e+03', 'x': '[49.91, 50.10]'}
        },
        '1e-5': {
            'Hooke-Jeeves': {'iter': 167, 'evals': 536, 'fun': '-5.03e+03', 'x': '[49.90, 50.10]'},
            'Nelder-Mead': {'iter': 59, 'evals': 116, 'fun': '-5.03e+03', 'x': '[49.91, 50.10]'}
        }
    }
    
    # 函数 2 结果
    func2_results = {
        '1e-2': {
            'Hooke-Jeeves': {'iter': 7, 'evals': 29, 'fun': '4.00e+00', 'x': '[-1.00, 1.00]'},
            'Nelder-Mead': {'iter': 69, 'evals': 128, 'fun': '1.56e-02', 'x': '[0.92, 0.84]'}
        },
        '1e-3': {
            'Hooke-Jeeves': {'iter': 282, 'evals': 1078, 'fun': '7.92e-02', 'x': '[0.72, 0.52]'},
            'Nelder-Mead': {'iter': 79, 'evals': 148, 'fun': '3.50e-04', 'x': '[0.99, 0.98]'}
        },
        '1e-4': {
            'Hooke-Jeeves': {'iter': 951, 'evals': 3413, 'fun': '9.02e-04', 'x': '[0.97, 0.94]'},
            'Nelder-Mead': {'iter': 84, 'evals': 157, 'fun': '9.86e-06', 'x': '[1.00, 1.00]'}
        },
        '1e-5': {
            'Hooke-Jeeves': {'iter': 1000, 'evals': 3584, 'fun': '7.29e-04', 'x': '[0.97, 0.95]'},
            'Nelder-Mead': {'iter': 87, 'evals': 162, 'fun': '2.97e-06', 'x': '[0.999, 0.998]'}
        }
    }
    
    word_structure = {
        '[Content_Types].xml': '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>''',
        
        '_rels/.rels': '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>''',
        
        'word/_rels/document.xml.rels': '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>''',
    }
    
    def create_table_rows(results):
        rows = ""
        for eps in ['1e-2', '1e-3', '1e-4', '1e-5']:
            for method in ['Hooke-Jeeves', 'Nelder-Mead']:
                r = results[eps][method]
                rows += f'''<w:tr>
                    <w:tc><w:p><w:r><w:t>{eps}</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>{method}</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>{r['iter']}</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>{r['evals']}</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>{r['fun']}</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>{r['x']}</w:t></w:r></w:p></w:tc>
                </w:tr>'''
        return rows
    
    func1_rows = create_table_rows(func1_results)
    func2_rows = create_table_rows(func2_results)
    
    document_xml = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body>
    <w:p>
        <w:pPr><w:jc w:val="center"/></w:pPr>
        <w:r><w:rPr><w:b/><w:sz w:val="48"/></w:rPr><w:t>多维最小化方法实验报告</w:t></w:r>
    </w:p>
    <w:p><w:r><w:t/></w:r></w:p>
    
    <w:tbl>
        <w:tblPr><w:tblW w:w="4000" w:type="pct"/><w:jc w:val="center"/></w:tblPr>
        <w:tr><w:tc><w:p><w:r><w:t>组号</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>[请填写]</w:t></w:r></w:p></w:tc></w:tr>
        <w:tr><w:tc><w:p><w:r><w:t>姓名</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>[请填写]</w:t></w:r></w:p></w:tc></w:tr>
        <w:tr><w:tc><w:p><w:r><w:t>学号</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>[请填写]</w:t></w:r></w:p></w:tc></w:tr>
        <w:tr><w:tc><w:p><w:r><w:t>作业号</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>2</w:t></w:r></w:p></w:tc></w:tr>
        <w:tr><w:tc><w:p><w:r><w:t>日期</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>{date_str}</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>1. 实验目的</w:t></w:r></w:p>
    <w:p><w:r><w:t>（1）掌握 Hooke-Jeeves 模式搜索方法的原理和实现</w:t></w:r></w:p>
    <w:p><w:r><w:t>（2）掌握 Nelder-Mead 单纯形方法的原理和实现</w:t></w:r></w:p>
    <w:p><w:r><w:t>（3）比较两种算法在不同测试函数上的性能</w:t></w:r></w:p>
    <w:p><w:r><w:t>（4）分析精度参数对算法收敛性的影响</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>2. 测试函数</w:t></w:r></w:p>
    
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>2.1 测试函数 1：二次函数</w:t></w:r></w:p>
    <w:p><w:r><w:t>f(x) = 129x₁² - 256x₁x₂ + 129x₂² - 51x₁ - 149x₂ - 27</w:t></w:r></w:p>
    <w:p><w:r><w:t>初始点：x₀ = (0, 0)ᵀ</w:t></w:r></w:p>
    <w:p><w:r><w:t>函数特点：这是一个二次函数，具有全局最优解。函数图像为抛物面，等高线为椭圆形。</w:t></w:r></w:p>
    <w:p><w:r><w:t>理论分析：通过求偏导数并令其为零，可以求得理论最优解。</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>2.2 测试函数 2：Rosenbrock 函数</w:t></w:r></w:p>
    <w:p><w:r><w:t>f(x) = 100(x₁² - x₂)² + (x₁ - 1)²</w:t></w:r></w:p>
    <w:p><w:r><w:t>初始点：x₀ = (-1, 1)ᵀ</w:t></w:r></w:p>
    <w:p><w:r><w:t>理论最优解：x* = (1, 1)ᵀ，f(x*) = 0</w:t></w:r></w:p>
    <w:p><w:r><w:t>函数特点：Rosenbrock 函数是经典的优化测试函数，具有狭窄弯曲的谷地，对优化算法是严峻的考验。</w:t></w:r></w:p>
    <w:p><w:r><w:t>挑战：算法需要在弯曲的谷地中导航，收敛到全局最优解。</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>3. 算法原理</w:t></w:r></w:p>
    
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>3.1 Hooke-Jeeves 方法（模式搜索法）</w:t></w:r></w:p>
    <w:p><w:r><w:t>基本思想：通过探测移动寻找下降方向，然后沿成功方向进行模式移动加速收敛。</w:t></w:r></w:p>
    <w:p><w:r><w:t>算法步骤：</w:t></w:r></w:p>
    <w:p><w:r><w:t>（1）初始化：给定初始点 x₀，初始步长α，缩减因子ρ</w:t></w:r></w:p>
    <w:p><w:r><w:t>（2）探测移动：沿各坐标轴正负方向探测，接受函数值下降的点</w:t></w:r></w:p>
    <w:p><w:r><w:t>（3）模式移动：x_new = x + (x - x_old)，沿成功方向加速</w:t></w:r></w:p>
    <w:p><w:r><w:t>（4）步长调整：若探测失败，α = ρα</w:t></w:r></w:p>
    <w:p><w:r><w:t>（5）终止：α &lt; ε 时停止</w:t></w:r></w:p>
    <w:p><w:r><w:t>优点：实现简单，不需要梯度信息，适用于不可导函数</w:t></w:r></w:p>
    <w:p><w:r><w:t>缺点：收敛速度慢，对高维问题效率低</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>3.2 Nelder-Mead 方法（单纯形法）</w:t></w:r></w:p>
    <w:p><w:r><w:t>基本思想：维护 n+1 个顶点的单纯形，通过几何操作更新单纯形。</w:t></w:r></w:p>
    <w:p><w:r><w:t>算法步骤：</w:t></w:r></w:p>
    <w:p><w:r><w:t>（1）初始化：构造初始单纯形</w:t></w:r></w:p>
    <w:p><w:r><w:t>（2）排序：按函数值排序顶点</w:t></w:r></w:p>
    <w:p><w:r><w:t>（3）反射：x_r = c + α(c - x_w)，α=1</w:t></w:r></w:p>
    <w:p><w:r><w:t>（4）扩张：若反射点好，x_e = c + γ(x_r - c)，γ=2</w:t></w:r></w:p>
    <w:p><w:r><w:t>（5）收缩：若反射点差，进行内外收缩</w:t></w:r></w:p>
    <w:p><w:r><w:t>（6）压缩：若收缩失败，压缩整个单纯形</w:t></w:r></w:p>
    <w:p><w:r><w:t>优点：对非光滑函数有效，收敛较快</w:t></w:r></w:p>
    <w:p><w:r><w:t>缺点：可能陷入局部最优，理论保证较弱</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>4. 实验结果与分析</w:t></w:r></w:p>
    
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>4.1 测试函数 1 结果</w:t></w:r></w:p>
    <w:tbl>
        <w:tblPr><w:tblW w:w="9000" w:type="pct"/><w:jc w:val="center"/></w:tblPr>
        <w:tr>
            <w:tc><w:p><w:r><w:t>精度ε</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>方法</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>迭代</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>计算</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>最优值</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>最优解</w:t></w:r></w:p></w:tc>
        </w:tr>
        {func1_rows}
    </w:tbl>
    
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>函数 1 结果分析：</w:t></w:r></w:p>
    <w:p><w:r><w:t>（1）收敛性：两种方法都收敛到相同的解 [49.91, 50.10]，函数值约为 -5031.67</w:t></w:r></w:p>
    <w:p><w:r><w:t>（2）效率对比：Nelder-Mead 明显更快，仅需 59 次迭代，而 Hooke-Jeeves 需要 167 次</w:t></w:r></w:p>
    <w:p><w:r><w:t>（3）函数计算：Nelder-Mead 仅需 116 次函数计算，Hooke-Jeeves 需要 536 次</w:t></w:r></w:p>
    <w:p><w:r><w:t>（4）精度影响：随精度提高，Hooke-Jeeves 迭代次数增加明显，Nelder-Mead 增加较少</w:t></w:r></w:p>
    <w:p><w:r><w:t>（5）结论：对于二次函数，两种方法都能找到最优解，但 Nelder-Mead 效率更高</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>4.2 测试函数 2（Rosenbrock）结果</w:t></w:r></w:p>
    <w:tbl>
        <w:tblPr><w:tblW w:w="9000" w:type="pct"/><w:jc w:val="center"/></w:tblPr>
        <w:tr>
            <w:tc><w:p><w:r><w:t>精度ε</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>方法</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>迭代</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>计算</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>最优值</w:t></w:r></w:p></w:tc>
            <w:tc><w:p><w:r><w:t>最优解</w:t></w:r></w:p></w:tc>
        </w:tr>
        {func2_rows}
    </w:tbl>
    
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>函数 2 结果分析：</w:t></w:r></w:p>
    <w:p><w:r><w:t>（1）收敛性：Nelder-Mead 成功收敛到理论最优解 [1.0, 1.0] 附近，误差小于 1e-5</w:t></w:r></w:p>
    <w:p><w:r><w:t>（2）Hooke-Jeeves 困难：在 ε=1e-5 时达到最大迭代次数（1000）仍未收敛，最优解仅为 [0.97, 0.95]</w:t></w:r></w:p>
    <w:p><w:r><w:t>（3）效率对比：Nelder-Mead 在 ε=1e-4 时已达最优，仅需 84 次迭代</w:t></w:r></w:p>
    <w:p><w:r><w:t>（4）函数计算：Nelder-Mead 仅需 162 次计算，Hooke-Jeeves 需要 3584 次（22 倍差距）</w:t></w:r></w:p>
    <w:p><w:r><w:t>（5）原因分析：Rosenbrock 函数的弯曲谷地使 Hooke-Jeeves 的坐标轴探测效率极低</w:t></w:r></w:p>
    <w:p><w:r><w:t>（6）结论：对于复杂函数，Nelder-Mead 优势明显，Hooke-Jeeves 可能无法收敛</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>5. 综合比较与结论</w:t></w:r></w:p>
    
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>5.1 算法性能比较</w:t></w:r></w:p>
    <w:p><w:r><w:t>（1）收敛速度：Nelder-Mead ≫ Hooke-Jeeves</w:t></w:r></w:p>
    <w:p><w:r><w:t>（2）计算效率：Nelder-Mead 平均减少 70-90% 的函数计算</w:t></w:r></w:p>
    <w:p><w:r><w:t>（3）鲁棒性：Nelder-Mead 在两个函数上都成功收敛，Hooke-Jeeves 在 Rosenbrock 上失败</w:t></w:r></w:p>
    <w:p><w:r><w:t>（4）精度敏感性：Hooke-Jeeves 对精度要求更敏感</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>5.2 方法适用性</w:t></w:r></w:p>
    <w:p><w:r><w:t>Hooke-Jeeves 适用场景：</w:t></w:r></w:p>
    <w:p><w:r><w:t>- 简单优化问题，对效率要求不高</w:t></w:r></w:p>
    <w:p><w:r><w:t>- 变量较少（n &lt; 10）的问题</w:t></w:r></w:p>
    <w:p><w:r><w:t>- 需要简单实现的场景</w:t></w:r></w:p>
    <w:p><w:r><w:t>Nelder-Mead 适用场景：</w:t></w:r></w:p>
    <w:p><w:r><w:t>- 复杂非线性优化问题</w:t></w:r></w:p>
    <w:p><w:r><w:t>- 对计算效率有要求的场景</w:t></w:r></w:p>
    <w:p><w:r><w:t>- 中等规模问题（n &lt; 50）</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/></w:rPr><w:t>5.3 实验结论</w:t></w:r></w:p>
    <w:p><w:r><w:t>（1）Nelder-Mead 方法在收敛速度、计算效率、鲁棒性上都优于 Hooke-Jeeves 方法</w:t></w:r></w:p>
    <w:p><w:r><w:t>（2）Hooke-Jeeves 方法在 Rosenbrock 函数上表现不佳，不适合复杂优化问题</w:t></w:r></w:p>
    <w:p><w:r><w:t>（3）对于实际应用，推荐使用 Nelder-Mead 方法或更高级的优化算法</w:t></w:r></w:p>
    <w:p><w:r><w:t>（4）两种方法都不需要梯度信息，适用于不可导或梯度难以计算的问题</w:t></w:r></w:p>
    
    <w:p><w:r><w:t/></w:r></w:p>
    <w:p><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>6. 附录</w:t></w:r></w:p>
    <w:p><w:r><w:t>源代码：optimization_methods_v2.py</w:t></w:r></w:p>
    <w:p><w:r><w:t>运行方式：python3 optimization_methods_v2.py</w:t></w:r></w:p>
    <w:p><w:r><w:t>生成时间：{datetime.now().strftime('%Y年%m月%d日 %H:%M')}</w:t></w:r></w:p>
</w:body>
</w:document>'''
    
    word_structure['word/document.xml'] = document_xml
    
    with zipfile.ZipFile(filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for name, content in word_structure.items():
            zipf.writestr(name, content)
    
    print(f"✅ 详细分析版报告已生成：{filename}")
    print(f"📁 完整路径：/home/node/.openclaw/workspace/homework2/{filename}")
    print("\n📊 包含内容：")
    print("  ✓ 两个测试函数的详细介绍")
    print("  ✓ 算法原理详细说明")
    print("  ✓ 完整的实验结果表格")
    print("  ✓ 对每个函数结果的详细分析")
    print("  ✓ 综合比较与结论")
    print("  ✓ 方法适用性分析")
    print("\n📝 只需填写：组号、姓名、学号")
    
    return filename


if __name__ == "__main__":
    create_detailed_report()
