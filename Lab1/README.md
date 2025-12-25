# Лабораторная работа: Решение задачи линейного программирования (ЗЛП)

Студент: Дущенко Даниил Александрович
Группа: К3341
Поток: 1.2
Вариант: 3

## 1. Математическая постановка задачи (Вариант 3)

Целевая функция:
Максимизировать 
Z=4x1+x2+2x3+3x4Z=4x 1 +x 2 +2x 3 +3x 4
​
Ограничения:x1+x2+x3≤9x 1 +x 2 +x 3 ≤9x2+2x3+x4=7x 2 +2x 3 +x 4 =7x1+x4≥3x 1​ +x 4​ ≥3x1,x2,x3,x4≥0x 1​ ,x 2​ ,x 3​ ,x 4​ ≥0

## 2. Краткое описание алгоритма решения

Для решения задачи реализован Симплекс-метод с использованием M-техники (метода больших штрафов).
Псевдокод алгоритма:
Считывание данных: Парсинг коэффициентов целевой функции и матрицы ограничений из текстового файла.
Канонизация:
Для неравенства ≤ вводится дополнительная переменная (slack variable).
Для неравенства ≥ вычитается избыточная переменная (surplus variable) и добавляется искусственная (artificial variable).
Для равенства = добавляется искусственная переменная.
Формирование М-задачи: Искусственным переменным в целевой функции присваивается коэффициент −M (при максимизации), где M — очень большое число.
Построение симплекс-таблицы: Формирование начального базиса из дополнительных и искусственных переменных.
Итерационный процесс:
Поиск ведущего столбца (наибольший по модулю отрицательный элемент в строке Z).
Поиск ведущей строки по минимальному симплексному отношению.
Выполнение элементарных преобразований строки (метод Гаусса-Жордана).
Проверка оптимальности: Если в строке Z нет отрицательных коэффициентов, оптимальное решение найдено.

## 3. Инструкция по запуску
Установите интерпретатор Python 3.x.
Установите библиотеку numpy (используется для работы с матрицами):

````Bash
pip install numpy

````
Создайте в папке с программой файл task.txt со следующим содержанием:

````Text
4 1 2 3
max
1 1 1 0 <= 9
0 1 2 1 = 7
1 0 0 1 >= 3
````

Запустите скрипт:

````Bash
python lab1.py
````

## 4. Код программы

````Python
import numpy as np

def simplex_method():
    # Чтение данных
    with open('task.txt', 'r') as f:
        lines = f.readlines()
    
    c = np.array([float(x) for x in lines[0].split()])
    mode = lines[1].strip().lower()
    
    A = []
    b = []
    ops = []
    for line in lines[2:]:
        parts = line.split()
        A.append([float(x) for x in parts[:-2]])
        ops.append(parts[-2])
        b.append(float(parts[-1]))

    n_vars = len(c)
    n_cons = len(A)
    M = 10**6

    # Канонизация и М-метод
    slack_vars = []
    artificial_vars = []
    for i, op in enumerate(ops):
        if op == '<=': slack_vars.append((i, 1))
        elif op == '>=': 
            slack_vars.append((i, -1))
            artificial_vars.append((i, 1))
        elif op == '=': 
            artificial_vars.append((i, 1))

    total_cols = n_vars + len(slack_vars) + len(artificial_vars) + 1
    table = np.zeros((n_cons + 1, total_cols))
    
    # Заполнение ограничений
    for i in range(n_cons):
        table[i, :n_vars] = A[i]
        table[i, -1] = b[i]

    curr_col = n_vars
    for i, val in slack_vars:
        table[i, curr_col] = val
        curr_col += 1
    
    art_start_col = curr_col
    for i, val in artificial_vars:
        table[i, curr_col] = val
        table[-1, curr_col] = M if mode == 'max' else -M
        curr_col += 1

    # Целевая функция
    table[-1, :n_vars] = -c if mode == 'max' else c

    # Обнуление искусственных переменных в целевой строке
    for i in range(n_cons):
        for j in range(art_start_col, total_cols - 1):
            if table[i, j] == 1:
                table[-1, :] -= table[-1, j] * table[i, :]

    # Итерации симплекса
    while np.min(table[-1, :-1]) < -1e-8:
        pivot_col = np.argmin(table[-1, :-1])
        ratios = []
        for i in range(n_cons):
            if table[i, pivot_col] > 1e-8:
                ratios.append(table[i, -1] / table[i, pivot_col])
            else:
                ratios.append(np.inf)
        
        if min(ratios) == np.inf: return "Unbounded"
        pivot_row = np.argmin(ratios)
        
        table[pivot_row, :] /= table[pivot_row, pivot_col]
        for r in range(n_cons + 1):
            if r != pivot_row:
                table[r, :] -= table[r, pivot_col] * table[pivot_row, :]

    # Результаты
    solution = np.zeros(n_vars)
    for j in range(n_vars):
        col = table[:-1, j]
        if np.count_nonzero(col) == 1 and np.sum(col) == 1:
            row = np.argmax(col)
            solution[j] = table[row, -1]
            
    print(f"Оптимальная точка: {solution}")
    print(f"Максимальное значение Z: {table[-1, -1]}")
    
    # БОНУС: Двойственная задача
    print("\n--- БОНУС: Двойственная задача ---")
    dual_y = np.abs(table[-1, n_vars : n_vars + n_cons])
    print(f"Оптимальные значения двойственных переменных y: {dual_y}")

simplex_method()
````

## 5. Демонстрация работы программы
Скриншот 1: Исходный файл task.txt

![Alt text](images/lab8.png)

Скриншот 2: Результат выполнения программы

![Alt text](images/lab7.png)

## 6. Сравнение с MS Excel (Поиск решения)

Для верификации задача была решена в MS Excel с использованием надстройки «Поиск решения».
Скриншот 3: Окно параметров «Поиска решения»

![Alt text](images/lab9.png)

Скриншот 4: Результат Excel

![Alt text](images/lab10.png)

Анализ: Ответы программы и MS Excel полностью совпали (x1=9,x4=7,Z=57x 1​ =9,x 4 =7,Z=57).

## 7. Рефлексивный вывод
В процессе выполнения работы я закрепил навыки перевода общей ЗЛП в каноническую форму. Основной трудностью стала программная реализация М-метода: необходимо было правильно «обнулить» коэффициенты при искусственных переменных в целевой строке перед началом итераций, иначе алгоритм уходил в бесконечный цикл или давал неверный ответ.
Полезным было изучение структуры симплекс-таблицы для поиска двойственных оценок (бонусное задание). Оказалось, что значения двойственных переменных уже содержатся в финальной строке под столбцами слак-переменных. Работа позволила глубже понять механику «Поиска решения» в Excel, который раньше воспринимался как «черный ящик». Трудности с парсингом файлов были преодолены за счет использования библиотеки numpy, которая значительно упрощает матричные операции.