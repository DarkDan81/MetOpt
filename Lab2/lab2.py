import numpy as np
import matplotlib.pyplot as plt
import time

def solve_global_optimization():
    func_str = "x**2 - 10 * np.cos(2 * np.pi * x) + 10"
    f = lambda x: eval(func_str)
    
    a, b = -2, 2.5
    eps = 0.01 
    
    xs_sample = np.linspace(a, b, 1000)
    grads = np.abs(np.diff(f(xs_sample)) / np.diff(xs_sample))
    L = np.max(grads) * 1.1 

    start_time = time.time()

    x_pts = [a, b]
    f_pts = [f(a), f(b)]
    
    def get_intersection(x1, x2, f1, f2):
        x_new = (f1 - f2 + L * (x1 + x2)) / (2 * L)
        p_new = (f1 + f2 + L * (x1 - x2)) / 2
        return x_new, p_new

    iterations = 0
    while True:
        iterations += 1
        p_nodes = []
        for i in range(len(x_pts) - 1):
            xn, pn = get_intersection(x_pts[i], x_pts[i+1], f_pts[i], f_pts[i+1])
            p_nodes.append((pn, xn, i)) 
            
        min_p, min_x, idx = min(p_nodes)
        
        current_f_min = min(f_pts)
        
        if current_f_min - min_p < eps:
            break
            
        new_f = f(min_x)
        x_pts.insert(idx + 1, min_x)
        f_pts.insert(idx + 1, new_f)

    end_time = time.time()
    
    plt.figure(figsize=(12, 7))
    x_graph = np.linspace(a, b, 500)
    plt.plot(x_graph, f(x_graph), 'b-', label='Исходная функция f(x)', linewidth=2)
    
    l_nodes_x = []
    l_nodes_y = []
    for i in range(len(x_pts) - 1):
        xn, pn = get_intersection(x_pts[i], x_pts[i+1], f_pts[i], f_pts[i+1])
        l_nodes_x.extend([x_pts[i], xn])
        l_nodes_y.extend([f_pts[i], pn])
    l_nodes_x.append(x_pts[-1])
    l_nodes_y.append(f_pts[-1])
    
    plt.plot(l_nodes_x, l_nodes_y, 'r--', alpha=0.6, label='Вспомогательная ломаная (нижняя оценка)')
    plt.scatter(x_pts, f_pts, color='black', s=10, label='Точки испытаний')
    
    best_idx = np.argmin(f_pts)
    res_x, res_f = x_pts[best_idx], f_pts[best_idx]
    
    plt.scatter([res_x], [res_f], color='red', s=100, zorder=5, label=f'Глобальный минимум: ({res_x:.3f}, {res_f:.3f})')
    
    plt.title(f"Поиск глобального экстремума (Метод Пиявского)\nИтераций: {iterations}, Время: {end_time-start_time:.4f} сек")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    print(f"Результаты:")
    print(f"Аргумент x_min: {res_x:.5f}")
    print(f"Значение f(x_min): {res_f:.5f}")
    print(f"Число итераций: {iterations}")
    print(f"Затраченное время: {end_time - start_time:.4f} сек")

solve_global_optimization()