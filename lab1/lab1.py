# -*- coding: utf-8 -*-
"""
Лабораторна робота №1
Дослідження ефективності послідовної та паралельної обробки даних у Python
Варіант №15: N = 500 000, діапазон 1–30 000, K = 200
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")  # рендеринг графіків у файл без GUI
import matplotlib.pyplot as plt


# Параметри варіанта №15
VARIANT = 15
N_ELEMENTS = 500_000
VAL_MIN = 1
VAL_MAX = 30_000
K_PARAM = 200
SEED = 42
PROCESS_COUNTS = [1, 2, 4, 8]


def process_value(x: int, k: int) -> float:
    """Обчислення цільової функції f(x) для одного елемента."""
    result = 0.0
    # Накопичення суми K доданків
    for i in range(1, k + 1):
        val = x + i
        result += math.sqrt(val) * math.sin(val)
    return result


def sequential_processing(data: list[int], k: int) -> list[float]:
    """Послідовна обробка масиву в одному процесі."""
    result = []
    for x in data:
        result.append(process_value(x, k))
    return result


def split_data(data: list[int], parts: int) -> list[list[int]]:
    """Розбиття масиву на задану кількість частин."""
    chunk_size = len(data) // parts
    chunks = []
    for i in range(parts):
        start = i * chunk_size
        # Остання частина забирає залишок елементів
        end = len(data) if i == parts - 1 else (i + 1) * chunk_size
        chunks.append(data[start:end])
    return chunks


def _process_chunk_entry(args: tuple[list[int], int]) -> list[float]:
    """Обгортка для передачі аргументів у робочий процес пулу."""
    chunk, k = args
    return sequential_processing(chunk, k)


def parallel_processing(data: list[int], k: int, n_processes: int, n_parts: int | None = None) -> list[float]:
    """Паралельна обробка масиву через пул процесів ProcessPoolExecutor."""
    parts = n_parts if n_parts is not None else n_processes
    chunks = split_data(data, parts)
    tasks = [(chunk, k) for chunk in chunks]

    # Запуск обробки частин у пулі та збирання результатів у початковому порядку
    result_parallel: list[float] = []
    with ProcessPoolExecutor(max_workers=n_processes) as executor:
        for partial in executor.map(_process_chunk_entry, tasks):
            result_parallel.extend(partial)
    return result_parallel


def build_charts(results_table: list[dict], out_dir: str) -> None:
    """Побудова та збереження графіків часу виконання, Speedup і Efficiency."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    # Підготовка векторів для осей графіків
    procs = [r["processes"] for r in results_table]
    times = [r["time_sec"] for r in results_table]
    speedups = [r["speedup"] for r in results_table]
    efficiencies = [r["efficiency_pct"] for r in results_table]

    # Графік 1: час виконання залежно від кількості процесів
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.plot(procs, times, marker="o", linewidth=2.2, markersize=7, color="#1f5aa6", label="Фактичний час виконання")
    for p, t in zip(procs, times):
        ax.annotate(f"{t:.3f} с", (p, t), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5)
    ax.set_title("Залежність часу виконання від кількості процесів (Варіант №15)", fontsize=12, pad=12)
    ax.set_xlabel("Кількість процесів, p", fontsize=11)
    ax.set_ylabel("Час виконання, с", fontsize=11)
    ax.set_xticks(procs)
    ax.set_ylim(0, max(times) * 1.16)
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_execution_time.png"))
    plt.close(fig)

    # Графік 2: реальний Speedup порівняно з лінією ідеального прискорення Sp = p
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.plot(procs, procs, linestyle="--", linewidth=1.8, color="#888888", label="Ідеальне прискорення (Sp = p)")
    ax.plot(procs, speedups, marker="s", linewidth=2.2, markersize=7, color="#d95f02", label="Реальне прискорення (Speedup)")
    for p, s in zip(procs, speedups):
        ax.annotate(f"{s:.2f}x", (p, s), textcoords="offset points", xytext=(0, -15 if p > 1 else 9), ha="center", fontsize=9.5)
    ax.set_title("Залежність прискорення (Speedup) від кількості процесів", fontsize=12, pad=12)
    ax.set_xlabel("Кількість процесів, p", fontsize=11)
    ax.set_ylabel("Прискорення, Sp", fontsize=11)
    ax.set_xticks(procs)
    ax.set_ylim(0, max(procs) * 1.1)
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_speedup.png"))
    plt.close(fig)

    # Графік 3: ефективність використання процесів (%)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.plot(procs, efficiencies, marker="^", linewidth=2.2, markersize=7, color="#2b8a3e", label="Ефективність (Efficiency)")
    ax.axhline(100.0, linestyle="--", linewidth=1.4, color="#888888", label="Ідеальна ефективність (100%)")
    for p, e in zip(procs, efficiencies):
        ax.annotate(f"{e:.1f}%", (p, e), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5)
    ax.set_title("Залежність ефективності (Efficiency) від кількості процесів", fontsize=12, pad=12)
    ax.set_xlabel("Кількість процесів, p", fontsize=11)
    ax.set_ylabel("Ефективність, %", fontsize=11)
    ax.set_xticks(procs)
    ax.set_ylim(0, 115)
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_efficiency.png"))
    plt.close(fig)


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cpu_total = os.cpu_count() or 1  # кількість логічних ядер CPU

    print("=" * 72)
    print("ЛАБОРАТОРНА РОБОТА №1")
    print("Дослідження ефективності послідовної та паралельної обробки даних у Python")
    print("=" * 72)
    print(f"Варіант: №{VARIANT}")
    print(f"Логічних процесорів у системі (os.cpu_count()): {cpu_total}")
    print(f"Параметри: N = {N_ELEMENTS:,}, діапазон [{VAL_MIN}; {VAL_MAX}], K = {K_PARAM}, seed = {SEED}")
    print("-" * 72)

    # Завдання 1: генерація вхідного масиву з фіксованим seed
    random.seed(SEED)
    t_gen0 = time.perf_counter()
    data = [random.randint(VAL_MIN, VAL_MAX) for _ in range(N_ELEMENTS)]
    t_gen = time.perf_counter() - t_gen0
    print(f"[Завдання 1] Згенеровано масив із {len(data):,} елементів за {t_gen:.4f} с.")
    print(f"             Перші 5 елементів: {data[:5]}")

    # Завдання 2: перевірка функції на малому тестовому масиві
    test_data = [10, 20, 30, 40, 50]
    test_res = sequential_processing(test_data, K_PARAM)
    print("\n[Завдання 2] Перевірка функції на тестовому наборі test_data = [10, 20, 30, 40, 50]:")
    for x_val, y_val in zip(test_data, test_res):
        print(f"             x = {x_val:>2d} -> f(x) = {y_val:12.6f}")

    # Завдання 3: замір еталонного часу послідовної обробки T1
    t0 = time.perf_counter()
    result_sequential = sequential_processing(data, K_PARAM)
    t_seq = time.perf_counter() - t0
    print(f"\n[Завдання 3] Час послідовної обробки (T1): {t_seq:.4f} с")
    print(f"             Перші 3 результати: {[round(v, 6) for v in result_sequential[:3]]}")

    # Завдання 4: перевірка розбиття масиву на 5 частин
    demo_chunks_5 = split_data(data, 5)
    print(f"\n[Завдання 4] Перевірка split_data(data, 5): кількість частин = {len(demo_chunks_5)}, "
          f"розміри = {[len(c) for c in demo_chunks_5]}")

    # Завдання 5: тестовий запуск паралельної обробки (5 частин на 4 процесах)
    t5_0 = time.perf_counter()
    res_5parts = parallel_processing(data, K_PARAM, n_processes=4, n_parts=5)
    t_5parts = time.perf_counter() - t5_0
    ok_5parts = all(
        math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
        for a, b in zip(result_sequential, res_5parts)
    )
    print(f"[Завдання 5] Паралельна обробка (5 частин, 4 процеси): час = {t_5parts:.4f} с, збіг = {ok_5parts}")

    # Завдання 6–8: серія вимірювань для p = 1, 2, 4, 8
    print("\n[Завдання 6–8] Дослідження продуктивності для кількості процесів 1, 2, 4, 8:")
    results_table: list[dict] = []

    # Довідковий замір накладних витрат пулу з 1 процесом
    t_pool1_0 = time.perf_counter()
    res_pool1 = parallel_processing(data, K_PARAM, n_processes=1, n_parts=1)
    t_pool1 = time.perf_counter() - t_pool1_0
    ok_pool1 = all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(result_sequential, res_pool1))

    # Базовий запис для p = 1
    results_table.append({
        "processes": 1,
        "time_sec": t_seq,
        "pool_1_time_sec": t_pool1,
        "speedup": 1.0,
        "efficiency_pct": 100.0,
        "exact_equal": result_sequential == res_pool1,
        "isclose_equal": ok_pool1,
    })

    # Заміри для багатопроцесорних конфігурацій
    for p in [2, 4, 8]:
        tp_0 = time.perf_counter()
        result_parallel = parallel_processing(data, K_PARAM, n_processes=p, n_parts=p)
        tp = time.perf_counter() - tp_0

        # Перевірка збігу з послідовним результатом
        exact_eq = (result_sequential == result_parallel)
        close_eq = all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            for a, b in zip(result_sequential, result_parallel)
        )
        # Розрахунок прискорення та ефективності
        speedup = t_seq / tp
        efficiency = (speedup / p) * 100.0

        results_table.append({
            "processes": p,
            "time_sec": tp,
            "speedup": speedup,
            "efficiency_pct": efficiency,
            "exact_equal": exact_eq,
            "isclose_equal": close_eq,
        })

    # Вивід підсумкової таблиці
    print("-" * 72)
    print(f"{'Кількість процесів':>18} | {'Час виконання, с':>16} | {'Speedup':>10} | {'Efficiency':>12} | {'Збіг':>6}")
    print("-" * 72)
    for r in results_table:
        print(f"{r['processes']:>18d} | {r['time_sec']:>16.4f} | {r['speedup']:>10.2f} | {r['efficiency_pct']:>11.2f}% | {str(r['isclose_equal']):>6}")
    print("-" * 72)
    print(f"(Довідково: ProcessPoolExecutor(max_workers=1) виконався за {t_pool1:.4f} с)")
    print(f"[Завдання 8] Перевірка result_sequential == result_parallel: {results_table[-1]['exact_equal']}")
    print(f"             Перевірка math.isclose(rel_tol=1e-9, abs_tol=1e-9): {results_table[-1]['isclose_equal']}")

    # Завдання 9: збереження графіків та JSON-звіту
    build_charts(results_table, out_dir)
    print("\n[Завдання 9] Графіки збережено у папці:")
    print(f"             - {os.path.join(out_dir, 'fig1_execution_time.png')}")
    print(f"             - {os.path.join(out_dir, 'fig2_speedup.png')}")
    print(f"             - {os.path.join(out_dir, 'fig3_efficiency.png')}")

    summary = {
        "variant": VARIANT,
        "cpu_count": cpu_total,
        "n_elements": N_ELEMENTS,
        "val_min": VAL_MIN,
        "val_max": VAL_MAX,
        "k_param": K_PARAM,
        "seed": SEED,
        "gen_time_sec": t_gen,
        "first_5_data": data[:5],
        "test_data": test_data,
        "test_results": test_res,
        "t_seq": t_seq,
        "t_pool1": t_pool1,
        "t_5parts_4procs": t_5parts,
        "ok_5parts": ok_5parts,
        "results_table": results_table,
    }
    with open(os.path.join(out_dir, "lab1_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
