# -*- coding: utf-8 -*-
"""
Лабораторна робота №3
Паралельна та асинхронна обробка незалежних задач
Набір даних: online_retail_II.csv
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import threading
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")  # рендеринг графіків у файл
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


IO_DELAY_SEC = 0.5  # затримка для імітації очікування I/O (с)


def resolve_csv_path() -> str:
    """Пошук файлу online_retail_II.csv."""
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in [
        os.path.join(here, "..", "data", "online_retail_II.csv"),
        os.path.join(here, "online_retail_II.csv"),
    ]:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError("Не знайдено online_retail_II.csv")


def load_and_prepare_data(csv_path: str) -> tuple[pd.DataFrame, dict]:
    """Завантаження CSV, перевірка структури, очищення та додавання стовпця Revenue."""
    t0 = time.perf_counter()
    raw_df = pd.read_csv(csv_path, low_memory=False)
    raw_df = raw_df.rename(columns={"Price": "UnitPrice", "Customer ID": "CustomerID"})

    # Збереження метаданих сирого набору
    raw_info = {
        "raw_rows": int(raw_df.shape[0]),
        "raw_cols": int(raw_df.shape[1]),
        "columns": list(raw_df.columns),
        "dtypes_before": {c: str(dt) for c, dt in raw_df.dtypes.items()},
        "missing_before": {c: int(v) for c, v in raw_df.isna().sum().items()},
    }

    # Перетворення типів та фільтрація некоректних/скасованих записів
    df = raw_df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")

    cancelled_mask = df["Invoice"].astype(str).str.startswith("C", na=False)
    df = df[
        (~cancelled_mask)
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & (df["Description"].notna())
        & (df["InvoiceDate"].notna())
    ].drop_duplicates().copy()

    # Додавання стовпця доходу
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    load_sec = time.perf_counter() - t0

    raw_info["prepared_rows"] = int(df.shape[0])
    raw_info["prepared_cols"] = int(df.shape[1])
    raw_info["dtypes_after"] = {c: str(dt) for c, dt in df.dtypes.items()}
    raw_info["load_and_prep_sec"] = load_sec
    return df, raw_info


def process_dataset_part(part_df: pd.DataFrame) -> dict:
    """Обчислення 6 аналітичних метрик для частини набору даних."""
    return {
        "records_count": int(len(part_df)),
        "unique_products": int(part_df["StockCode"].nunique(dropna=True)),
        "unique_customers": int(part_df["CustomerID"].nunique(dropna=True)),
        "total_revenue": float(part_df["Revenue"].sum()),
        "mean_unit_price": float(part_df["UnitPrice"].mean()),
        "max_quantity": int(part_df["Quantity"].max()),
    }


def split_into_parts(df: pd.DataFrame, n_parts: int = 4) -> list[pd.DataFrame]:
    """Розбиття DataFrame на n_parts незалежних частин."""
    indices = np.array_split(np.arange(len(df)), n_parts)
    return [df.iloc[idx].copy() for idx in indices]


def run_sequential(parts: list[pd.DataFrame]) -> tuple[list[dict], float]:
    """Послідовна обробка всіх частин у головному потоці."""
    t0 = time.perf_counter()
    results = [process_dataset_part(part) for part in parts]
    return results, time.perf_counter() - t0


def run_threading(parts: list[pd.DataFrame]) -> tuple[list[dict], float]:
    """Багатопотокова обробка через окремі потоки threading.Thread."""
    results: list[dict | None] = [None] * len(parts)

    # Запис результату за індексом частини без гонитви даних
    def worker(idx: int, chunk: pd.DataFrame) -> None:
        results[idx] = process_dataset_part(chunk)

    t0 = time.perf_counter()
    threads = [
        threading.Thread(target=worker, args=(i, part), name=f"ChunkWorker-{i+1}")
        for i, part in enumerate(parts)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return [r for r in results if r is not None], time.perf_counter() - t0


def run_thread_pool(parts: list[pd.DataFrame], max_workers: int) -> tuple[list[dict], float]:
    """Обробка частин через пул потоків ThreadPoolExecutor."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_dataset_part, parts))
    return results, time.perf_counter() - t0


async def _async_process_part(part: pd.DataFrame) -> dict:
    """Корутина обробки частини даних без зовнішнього I/O."""
    await asyncio.sleep(0)  # передача керування циклу подій
    return process_dataset_part(part)


async def _run_asyncio_coro(parts: list[pd.DataFrame]) -> list[dict]:
    """Конкурентний запуск задач через create_task() та gather()."""
    tasks = [asyncio.create_task(_async_process_part(part)) for part in parts]
    return list(await asyncio.gather(*tasks))


def run_asyncio_cpu(parts: list[pd.DataFrame]) -> tuple[list[dict], float]:
    """Запуск асинхронної обробки без очікування I/O."""
    t0 = time.perf_counter()
    results = asyncio.run(_run_asyncio_coro(parts))
    return results, time.perf_counter() - t0


# --- Реалізації для I/O-залежних задач ---

def process_part_with_blocking_io(part: pd.DataFrame, delay: float = IO_DELAY_SEC) -> dict:
    """Блокуюча імітація I/O + обчислення метрик частини."""
    time.sleep(delay)
    return process_dataset_part(part)


def run_io_sequential(parts: list[pd.DataFrame], delay: float = IO_DELAY_SEC) -> tuple[list[dict], float]:
    """Послідовне виконання I/O-залежних задач."""
    t0 = time.perf_counter()
    results = [process_part_with_blocking_io(part, delay) for part in parts]
    return results, time.perf_counter() - t0


def run_io_threading(parts: list[pd.DataFrame], delay: float = IO_DELAY_SEC) -> tuple[list[dict], float]:
    """Виконання I/O-залежних задач через threading.Thread."""
    results: list[dict | None] = [None] * len(parts)

    def worker(idx: int, chunk: pd.DataFrame) -> None:
        results[idx] = process_part_with_blocking_io(chunk, delay)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i, part)) for i, part in enumerate(parts)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return [r for r in results if r is not None], time.perf_counter() - t0


def run_io_thread_pool(parts: list[pd.DataFrame], max_workers: int, delay: float = IO_DELAY_SEC) -> tuple[list[dict], float]:
    """Виконання I/O-залежних задач через ThreadPoolExecutor."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_part_with_blocking_io, part, delay) for part in parts]
        results = [f.result() for f in futures]
    return results, time.perf_counter() - t0


async def _async_process_part_io(part: pd.DataFrame, delay: float = IO_DELAY_SEC) -> dict:
    """Неблокуюче очікування I/O у корутині + обробка частини."""
    await asyncio.sleep(delay)
    return process_dataset_part(part)


async def _run_io_asyncio_coro(parts: list[pd.DataFrame], delay: float = IO_DELAY_SEC) -> list[dict]:
    """Одночасний запуск I/O-корутин через create_task() та gather()."""
    tasks = [asyncio.create_task(_async_process_part_io(part, delay)) for part in parts]
    return list(await asyncio.gather(*tasks))


def run_io_asyncio(parts: list[pd.DataFrame], delay: float = IO_DELAY_SEC) -> tuple[list[dict], float]:
    """Запуск асинхронного виконання I/O-залежних задач."""
    t0 = time.perf_counter()
    results = asyncio.run(_run_io_asyncio_coro(parts, delay))
    return results, time.perf_counter() - t0


def check_equal_part_results(ref: list[dict], other: list[dict]) -> bool:
    """Перевірка еквівалентності результатів по всіх частинах набору."""
    if len(ref) != len(other):
        return False
    for a, b in zip(ref, other):
        if (
            a["records_count"] != b["records_count"]
            or a["unique_products"] != b["unique_products"]
            or a["unique_customers"] != b["unique_customers"]
            or a["max_quantity"] != b["max_quantity"]
            or not math.isclose(a["total_revenue"], b["total_revenue"], rel_tol=1e-9, abs_tol=1e-6)
            or not math.isclose(a["mean_unit_price"], b["mean_unit_price"], rel_tol=1e-9, abs_tol=1e-9)
        ):
            return False
    return True


def build_charts(cpu_rows: list[dict], io_rows: list[dict], out_dir: str) -> None:
    """Побудова порівняльних діаграм часу виконання та Speedup."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [r["short_label"] for r in io_rows]
    cpu_times = [r["time_sec"] for r in cpu_rows]
    io_times = [r["time_sec"] for r in io_rows]

    # Графік 1: час виконання з I/O та без I/O
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=200)
    b1 = ax.bar(x - width / 2, cpu_times, width, label="Без очікування I/O (обробка даних)", color="#1f5aa6")
    b2 = ax.bar(x + width / 2, io_times, width, label=f"Із очікуванням I/O ({IO_DELAY_SEC} с / задача)", color="#d95f02")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)
    ax.set_title("Порівняння часу виконання реалізацій (4 частини набору Online Retail II)", fontsize=11.5, pad=12)
    ax.set_ylabel("Час виконання, с", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylim(0, max(io_times) * 1.18)
    ax.grid(True, axis="y", linestyle="--", alpha=0.55)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_execution_times.png"))
    plt.close(fig)

    # Графік 2: прискорення Speedup для обох режимів
    cpu_sp = [r["speedup"] for r in cpu_rows]
    io_sp = [r["speedup"] for r in io_rows]
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=200)
    b1 = ax.bar(x - width / 2, cpu_sp, width, label="Speedup (без очікування I/O)", color="#3b7ddd")
    b2 = ax.bar(x + width / 2, io_sp, width, label="Speedup (I/O-залежні задачі)", color="#2b8a3e")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}x", (bar.get_x() + bar.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8.5)
    ax.axhline(1.0, linestyle="--", linewidth=1.2, color="#777777")
    ax.set_title("Порівняння прискорення (Speedup) багатопотокових та асинхронних реалізацій", fontsize=11.5, pad=12)
    ax.set_ylabel("Прискорення (Speedup)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylim(0, max(io_sp) * 1.2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.55)
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_speedup_comparison.png"))
    plt.close(fig)


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = resolve_csv_path()

    print("=" * 78)
    print("ЛАБОРАТОРНА РОБОТА №3")
    print("Паралельна та асинхронна обробка незалежних задач (online_retail_II.csv)")
    print("=" * 78)

    # Завдання 1–3: підготовка даних і поділ на 4 частини
    df, prep_info = load_and_prepare_data(csv_path)
    print(f"[Завдання 1] Завантажено {prep_info['raw_rows']:,} записів, після підготовки = {prep_info['prepared_rows']:,} записів, "
          f"стовпців = {prep_info['prepared_cols']} (додано Revenue, InvoiceDate -> datetime64).")

    parts = split_into_parts(df, 4)
    print(f"[Завдання 3] Набір розділено на {len(parts)} незалежні частини: {[len(p) for p in parts]}")

    N_REP = 3  # кількість повторів для усереднення часу

    # Завдання 4: послідовна обробка
    seq_times = []
    seq_res = []
    for _ in range(N_REP):
        seq_res, dt = run_sequential(parts)
        seq_times.append(dt)
    t_seq = sum(seq_times) / len(seq_times)

    print("\n[Завдання 2, 4] Результати обробки кожної з 4 частин (послідовно):")
    for idx, r in enumerate(seq_res, start=1):
        print(f"  Частина {idx}: записів={r['records_count']:,}, унік.товарів={r['unique_products']:,}, "
              f"унік.клієнтів={r['unique_customers']:,}, дохід={r['total_revenue']:,.2f}, "
              f"сер.ціна={r['mean_unit_price']:.2f}, макс.кільк.={r['max_quantity']:,}")

    # Завдання 5: обробка через threading.Thread (4 потоки)
    th_times = []
    th_res = []
    for _ in range(N_REP):
        th_res, dt = run_threading(parts)
        th_times.append(dt)
    t_threading = sum(th_times) / len(th_times)

    # Завдання 6: обробка через ThreadPoolExecutor (2, 4, 8 потоків)
    tpe_times: dict[int, float] = {}
    for workers in [2, 4, 8]:
        dts = []
        res_w = []
        for _ in range(N_REP):
            res_w, dt = run_thread_pool(parts, workers)
            dts.append(dt)
        tpe_times[workers] = sum(dts) / len(dts)
        assert check_equal_part_results(seq_res, res_w), f"Розбіжність для TPE-{workers}!"

    # Завдання 7: асинхронна обробка через asyncio
    as_times = []
    as_res = []
    for _ in range(N_REP):
        as_res, dt = run_asyncio_cpu(parts)
        as_times.append(dt)
    t_asyncio_cpu = sum(as_times) / len(as_times)

    assert check_equal_part_results(seq_res, th_res), "Розбіжність для threading!"
    assert check_equal_part_results(seq_res, as_res), "Розбіжність для asyncio!"

    # Формування рядка метрик Speedup та Efficiency
    def make_row(method: str, short_label: str, workers: int, t_val: float, t_base: float) -> dict:
        sp = t_base / t_val
        eff = (sp / workers) * 100.0
        return {
            "method": method,
            "short_label": short_label,
            "workers": workers,
            "time_sec": t_val,
            "speedup": sp,
            "efficiency_pct": eff,
        }

    cpu_table = [
        make_row("Послідовне виконання", "Sequential", 1, t_seq, t_seq),
        make_row("threading.Thread (4 потоки)", "threading (4)", 4, t_threading, t_seq),
        make_row("ThreadPoolExecutor (2 потоки)", "ThreadPool (2)", 2, tpe_times[2], t_seq),
        make_row("ThreadPoolExecutor (4 потоки)", "ThreadPool (4)", 4, tpe_times[4], t_seq),
        make_row("ThreadPoolExecutor (8 потоків)", "ThreadPool (8)", 8, tpe_times[8], t_seq),
        make_row("asyncio (create_task + gather, 4 задачі)", "asyncio (4 tasks)", 4, t_asyncio_cpu, t_seq),
    ]

    print("\n[Завдання 4–7, 9] Таблиця 1 — Обробка частин набору даних (без очікування I/O):")
    print("-" * 82)
    print(f"{'Спосіб виконання':<40} | {'Виконавці':>9} | {'Час, с':>9} | {'Speedup':>8} | {'Efficiency':>10}")
    print("-" * 82)
    for r in cpu_table:
        print(f"{r['method']:<40} | {r['workers']:>9d} | {r['time_sec']:>9.4f} | "
              f"{r['speedup']:>8.2f} | {r['efficiency_pct']:>9.2f}%")
    print("-" * 82)

    # Завдання 8: серія замірів для I/O-залежних задач
    io_seq_res, t_io_seq = run_io_sequential(parts, IO_DELAY_SEC)
    io_th_res, t_io_th = run_io_threading(parts, IO_DELAY_SEC)
    io_tpe2_res, t_io_tpe2 = run_io_thread_pool(parts, 2, IO_DELAY_SEC)
    io_tpe4_res, t_io_tpe4 = run_io_thread_pool(parts, 4, IO_DELAY_SEC)
    io_tpe8_res, t_io_tpe8 = run_io_thread_pool(parts, 8, IO_DELAY_SEC)
    io_as_res, t_io_as = run_io_asyncio(parts, IO_DELAY_SEC)

    for cand in [io_th_res, io_tpe2_res, io_tpe4_res, io_tpe8_res, io_as_res]:
        assert check_equal_part_results(io_seq_res, cand), "Розбіжність результатів в I/O тесті!"

    io_table = [
        make_row("Послідовне виконання (I/O)", "Sequential", 1, t_io_seq, t_io_seq),
        make_row("threading.Thread (4 потоки, I/O)", "threading (4)", 4, t_io_th, t_io_seq),
        make_row("ThreadPoolExecutor (2 потоки, I/O)", "ThreadPool (2)", 2, t_io_tpe2, t_io_seq),
        make_row("ThreadPoolExecutor (4 потоки, I/O)", "ThreadPool (4)", 4, t_io_tpe4, t_io_seq),
        make_row("ThreadPoolExecutor (8 потоків, I/O)", "ThreadPool (8)", 8, t_io_tpe8, t_io_seq),
        make_row("asyncio (create_task + gather, I/O)", "asyncio (4 tasks)", 4, t_io_as, t_io_seq),
    ]

    print(f"\n[Завдання 8–10] Таблиця 2 — Виконання I/O-залежних задач (затримка I/O = {IO_DELAY_SEC} с на частину):")
    print("-" * 82)
    print(f"{'Спосіб виконання':<40} | {'Виконавці':>9} | {'Час, с':>9} | {'Speedup':>8} | {'Efficiency':>10}")
    print("-" * 82)
    for r in io_table:
        print(f"{r['method']:<40} | {r['workers']:>9d} | {r['time_sec']:>9.4f} | "
              f"{r['speedup']:>8.2f} | {r['efficiency_pct']:>9.2f}%")
    print("-" * 82)

    # Завдання 9–10: збереження графіків та підсумкового JSON
    build_charts(cpu_table, io_table, out_dir)

    summary = {
        "prep_info": prep_info,
        "part_sizes": [len(p) for p in parts],
        "part_results": seq_res,
        "io_delay_sec": IO_DELAY_SEC,
        "cpu_table": cpu_table,
        "io_table": io_table,
    }
    with open(os.path.join(out_dir, "lab3_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
