# Лабораторна робота №3 — Паралельна та асинхронна обробка незалежних задач

Порівняння послідовного виконання, `threading.Thread`, `ThreadPoolExecutor` (`2, 4, 8` потоків) та `asyncio` (`create_task` + `gather`) на обчислювальних та I/O-залежних задачах (`online_retail_II.csv`).

## Запуск

```bash
cd lab3
python lab3.py
```

## Графіки результатів

![fig1_execution_times.png](./fig1_execution_times.png)

![fig2_speedup_comparison.png](./fig2_speedup_comparison.png)
