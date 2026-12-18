# Лабораторна робота №2 — Паралельна обробка наборів даних із multiprocessing

Первинний аналіз, очищення та багатопроцесорна агрегація набору `Online Retail II` (`1 067 371` запис) за допомогою `multiprocessing.Pool` (`starmap`), перевірка точності злиття часткових результатів та дослідження `1, 2, 4, 8` процесів.

## Запуск

```bash
cd lab2
python lab2.py
```

## Графіки результатів

![fig1_execution_time.png](./fig1_execution_time.png)

![fig2_speedup.png](./fig2_speedup.png)

![fig3_efficiency.png](./fig3_efficiency.png)
