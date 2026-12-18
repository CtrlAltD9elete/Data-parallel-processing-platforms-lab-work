# -*- coding: utf-8 -*-
"""
Лабораторна робота №2
Паралельна обробка наборів даних із використанням multiprocessing
Набір даних: Online Retail II
"""

import json
import math
from multiprocessing import Pool
import os
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")  # рендеринг графіків без GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROCESS_COUNTS = [1, 2, 4, 8]


def resolve_data_dir() -> str:
    """Пошук каталогу з датасетом online_retail_II.csv."""
    here = os.path.dirname(os.path.abspath(__file__))
    for c in [os.path.join(here, "..", "data"), here]:
        if os.path.exists(os.path.join(c, "online_retail_II.csv")):
            return os.path.abspath(c)
    raise FileNotFoundError("Не знайдено online_retail_II.csv у папці data/")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Уніфікація назв стовпців різних релізів датасету."""
    return df.rename(columns={"Price": "UnitPrice", "Customer ID": "CustomerID"})


def primary_analysis(df: pd.DataFrame, name: str) -> dict:
    """Первинний аналіз: розмірність, типи, пропуски, дублікати."""
    missing_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    dtypes_map = {col: str(dt) for col, dt in df.dtypes.items()}
    dup_count = int(df.duplicated().sum())
    return {
        "name": name,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": dtypes_map,
        "missing_per_col": missing_per_col,
        "missing_total": int(sum(missing_per_col.values())),
        "duplicates": dup_count,
    }


def prepare_dataset(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """Очищення даних, приведення типів і розрахунок стовпця Revenue."""
    work = df.copy()
    # Приведення дати та числових полів
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce")
    work["UnitPrice"] = pd.to_numeric(work["UnitPrice"], errors="coerce")

    # Виявлення скасованих транзакцій (префікс 'C' в Invoice)
    invoice_str = work["Invoice"].astype(str)
    cancelled_mask = invoice_str.str.startswith("C", na=False)
    cancelled_count = int(cancelled_mask.sum())

    # Підрахунок некоректних значень і пропусків до очищення
    neg_or_zero_qty = int((work["Quantity"] <= 0).sum())
    neg_or_zero_price = int((work["UnitPrice"] <= 0).sum())
    missing_desc = int(work["Description"].isna().sum())
    missing_cust = int(work["CustomerID"].isna().sum())

    qty_min_raw = float(work["Quantity"].min())
    qty_max_raw = float(work["Quantity"].max())
    price_min_raw = float(work["UnitPrice"].min())
    price_max_raw = float(work["UnitPrice"].max())

    # Фільтрація валідних продажів і видалення дублікатів
    cleaned = work[
        (~cancelled_mask)
        & (work["Quantity"] > 0)
        & (work["UnitPrice"] > 0)
        & (work["Description"].notna())
        & (work["InvoiceDate"].notna())
    ].drop_duplicates().copy()

    # Формування розрахункового показника виручки
    cleaned["Revenue"] = cleaned["Quantity"] * cleaned["UnitPrice"]

    prep_stats = {
        "name": name,
        "rows_before": int(len(work)),
        "rows_after": int(len(cleaned)),
        "missing_description": missing_desc,
        "missing_customer_id": missing_cust,
        "cancelled_transactions": cancelled_count,
        "cancelled_pct": round(cancelled_count / len(work) * 100.0, 2),
        "qty_le_zero": neg_or_zero_qty,
        "price_le_zero": neg_or_zero_price,
        "qty_min_raw": qty_min_raw,
        "qty_max_raw": qty_max_raw,
        "price_min_raw": price_min_raw,
        "price_max_raw": price_max_raw,
    }
    return cleaned, prep_stats


def filter_above_mean(df: pd.DataFrame, name: str) -> dict:
    """Відбір записів із виручкою вище середньої (Revenue > mean)."""
    mean_rev = float(df["Revenue"].mean())
    filtered = df[df["Revenue"] > mean_rev]
    count_above = int(len(filtered))
    share_pct = (count_above / len(df)) * 100.0
    sum_above = float(filtered["Revenue"].sum())
    return {
        "name": name,
        "mean_revenue": mean_rev,
        "total_records": int(len(df)),
        "filtered_count": count_above,
        "filtered_share_pct": share_pct,
        "filtered_revenue_sum": sum_above,
    }


def group_and_top10(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Групування за Country та формування таблиці Top-10 країн за виручкою."""
    grouped = (
        df.groupby("Country", as_index=False)["Revenue"]
        .agg(count="count", total_revenue="sum", mean_revenue="mean")
        .sort_values(by="total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    top10 = [
        {
            "rank": idx + 1,
            "country": str(row["Country"]),
            "count": int(row["count"]),
            "total_revenue": float(row["total_revenue"]),
            "mean_revenue": float(row["mean_revenue"]),
        }
        for idx, row in grouped.head(10).iterrows()
    ]
    return grouped, top10


def split_dataframe(df: pd.DataFrame, n_parts: int) -> list[pd.DataFrame]:
    """Розділення DataFrame на n_parts рівних частин через індекси np.array_split."""
    index_chunks = np.array_split(np.arange(len(df)), n_parts)
    return [df.iloc[idx].copy() for idx in index_chunks]


def process_chunk(df: pd.DataFrame, value_column: str, group_column: str) -> dict:
    """Обчислення загальних і групових метрик для однієї частини DataFrame."""
    values = df[value_column].tolist()
    groups = df[group_column].tolist()

    n = len(values)
    if n == 0:
        return {
            "count": 0,
            "sum": 0.0,
            "mean": 0.0,
            "min": float("inf"),
            "max": float("-inf"),
            "groups": {},
        }

    total_sum = 0.0
    min_val = values[0]
    max_val = values[0]
    group_acc: dict[str, list[float]] = {}  # група -> [кількість, сума]

    # Однопрохідна агрегація значень і груп
    for v, g in zip(values, groups):
        val = float(v)
        total_sum += val
        if val < min_val:
            min_val = val
        if val > max_val:
            max_val = val
        acc = group_acc.get(g)
        if acc is None:
            group_acc[g] = [1, val]
        else:
            acc[0] += 1
            acc[1] += val

    group_stats = {
        str(g): {
            "count": int(cnt_sum[0]),
            "sum": float(cnt_sum[1]),
            "mean": float(cnt_sum[1] / cnt_sum[0]),
        }
        for g, cnt_sum in group_acc.items()
    }

    return {
        "count": n,
        "sum": total_sum,
        "mean": total_sum / n,
        "min": min_val,
        "max": max_val,
        "groups": group_stats,
    }


def merge_chunk_results(partial_results: list[dict]) -> dict:
    """Злиття часткових результатів від робочих процесів пулу."""
    total_count = 0
    total_sum = 0.0
    global_min = float("inf")
    global_max = float("-inf")
    merged_groups_acc: dict[str, list[float]] = {}

    # Агрегація сум, кількостей, екстремумів та групових лічильників
    for res in partial_results:
        if res["count"] == 0:
            continue
        total_count += res["count"]
        total_sum += res["sum"]
        if res["min"] < global_min:
            global_min = res["min"]
        if res["max"] > global_max:
            global_max = res["max"]

        for g, g_stat in res["groups"].items():
            acc = merged_groups_acc.get(g)
            if acc is None:
                merged_groups_acc[g] = [g_stat["count"], g_stat["sum"]]
            else:
                acc[0] += g_stat["count"]
                acc[1] += g_stat["sum"]

    # Точне зважене середнє через відношення загальної суми до кількості
    global_mean = total_sum / total_count if total_count > 0 else 0.0
    merged_groups = {
        g: {
            "count": int(acc[0]),
            "sum": float(acc[1]),
            "mean": float(acc[1] / acc[0]),
        }
        for g, acc in merged_groups_acc.items()
    }

    # Формування Top-10 країн за сумарною виручкою
    sorted_top10 = sorted(
        merged_groups.items(),
        key=lambda kv: kv[1]["sum"],
        reverse=True,
    )[:10]

    top10 = [
        {
            "rank": idx + 1,
            "country": g,
            "count": st["count"],
            "total_revenue": st["sum"],
            "mean_revenue": st["mean"],
        }
        for idx, (g, st) in enumerate(sorted_top10)
    ]

    return {
        "count": total_count,
        "sum": total_sum,
        "mean": global_mean,
        "min": global_min,
        "max": global_max,
        "groups": merged_groups,
        "top10": top10,
    }


def verify_results(seq_res: dict, par_res: dict) -> dict:
    """Порівняння результатів послідовної та паралельної обробки з допуском rel_tol=1e-9."""
    count_ok = seq_res["count"] == par_res["count"]
    sum_ok = math.isclose(seq_res["sum"], par_res["sum"], rel_tol=1e-9, abs_tol=1e-6)
    mean_ok = math.isclose(seq_res["mean"], par_res["mean"], rel_tol=1e-9, abs_tol=1e-9)
    min_ok = math.isclose(seq_res["min"], par_res["min"], rel_tol=1e-9, abs_tol=1e-9)
    max_ok = math.isclose(seq_res["max"], par_res["max"], rel_tol=1e-9, abs_tol=1e-9)

    # Перевірка всіх груп
    groups_ok = set(seq_res["groups"].keys()) == set(par_res["groups"].keys())
    if groups_ok:
        for g, s_st in seq_res["groups"].items():
            p_st = par_res["groups"][g]
            if (
                s_st["count"] != p_st["count"]
                or not math.isclose(s_st["sum"], p_st["sum"], rel_tol=1e-9, abs_tol=1e-6)
                or not math.isclose(s_st["mean"], p_st["mean"], rel_tol=1e-9, abs_tol=1e-9)
            ):
                groups_ok = False
                break

    # Перевірка порядку країн у Top-10
    seq_top10_countries = [
        g for g, _ in sorted(seq_res["groups"].items(), key=lambda kv: kv[1]["sum"], reverse=True)[:10]
    ]
    par_top10_countries = [item["country"] for item in par_res["top10"]]
    top10_ok = seq_top10_countries == par_top10_countries

    all_ok = all([count_ok, sum_ok, mean_ok, min_ok, max_ok, groups_ok, top10_ok])
    return {
        "count_ok": count_ok,
        "sum_ok": sum_ok,
        "mean_ok": mean_ok,
        "min_ok": min_ok,
        "max_ok": max_ok,
        "groups_ok": groups_ok,
        "top10_ok": top10_ok,
        "all_ok": all_ok,
    }


def _warmup_worker(_: int) -> int:
    """Попередня ініціалізація дочірнього процесу пулу."""
    return os.getpid()


def build_charts(bench_rows: list[dict], out_dir: str) -> None:
    """Побудова графіків часу виконання, Speedup та Efficiency (%)."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    procs = [r["processes"] for r in bench_rows]
    times = [r["time_sec"] for r in bench_rows]
    speedups = [r["speedup"] for r in bench_rows]
    effs = [r["efficiency_pct"] for r in bench_rows]

    # Графік 1: час виконання
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.plot(procs, times, marker="o", linewidth=2.2, markersize=7, color="#1f5aa6", label="Час обробки набору даних")
    for p, t in zip(procs, times):
        ax.annotate(f"{t:.4f} с", (p, t), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5)
    ax.set_title("Залежність часу виконання від кількості процесів (multiprocessing.Pool)", fontsize=11.5, pad=12)
    ax.set_xlabel("Кількість процесів, p", fontsize=11)
    ax.set_ylabel("Час виконання, с", fontsize=11)
    ax.set_xticks(procs)
    ax.set_ylim(0, max(times) * 1.18)
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_execution_time.png"))
    plt.close(fig)

    # Графік 2: прискорення Speedup
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.plot(procs, procs, linestyle="--", linewidth=1.8, color="#888888", label="Ідеальне прискорення (Sp = p)")
    ax.plot(procs, speedups, marker="s", linewidth=2.2, markersize=7, color="#d95f02", label="Реальне прискорення (Speedup)")
    for p, s in zip(procs, speedups):
        ax.annotate(f"{s:.2f}x", (p, s), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5)
    ax.set_title("Залежність Speedup від кількості процесів (Online Retail II)", fontsize=11.5, pad=12)
    ax.set_xlabel("Кількість процесів, p", fontsize=11)
    ax.set_ylabel("Speedup, Sp", fontsize=11)
    ax.set_xticks(procs)
    ax.set_ylim(0, max(max(procs), max(speedups)) * 1.1)
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_speedup.png"))
    plt.close(fig)

    # Графік 3: ефективність Efficiency (%)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=200)
    ax.plot(procs, effs, marker="^", linewidth=2.2, markersize=7, color="#2b8a3e", label="Ефективність (Efficiency, %)")
    ax.axhline(100.0, linestyle="--", linewidth=1.4, color="#888888", label="Ідеальний рівень (100%)")
    for p, e in zip(procs, effs):
        ax.annotate(f"{e:.1f}%", (p, e), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5)
    ax.set_title("Залежність Efficiency (%) від кількості процесів", fontsize=11.5, pad=12)
    ax.set_xlabel("Кількість процесів, p", fontsize=11)
    ax.set_ylabel("Efficiency, %", fontsize=11)
    ax.set_xticks(procs)
    ax.set_ylim(0, max(115.0, max(effs) * 1.15))
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_efficiency.png"))
    plt.close(fig)


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = resolve_data_dir()
    cpu_total = os.cpu_count() or 1

    print("=" * 76)
    print("ЛАБОРАТОРНА РОБОТА №2")
    print("Паралельна обробка наборів даних із використанням multiprocessing")
    print("=" * 76)
    print(f"Доступна кількість логічних процесорів (os.cpu_count()): {cpu_total}")

    # Завдання 1: читання CSV-наборів
    datasets_raw: dict[str, pd.DataFrame] = {}
    for label, fname in [
        ("Year 2009-2010", "online_retail_2009_2010.csv"),
        ("Year 2010-2011", "online_retail_2010_2011.csv"),
        ("Combined (2009-2011)", "online_retail_II.csv"),
    ]:
        fpath = os.path.join(data_dir, fname)
        if os.path.exists(fpath):
            datasets_raw[label] = normalize_columns(pd.read_csv(fpath, low_memory=False))

    print(f"[Завдання 1] Завантажено наборів даних: {len(datasets_raw)}")

    # Завдання 2: первинний аналіз кожного набору
    primary_list = []
    print("\n[Завдання 2] Первинний аналіз наборів даних:")
    for label, raw_df in datasets_raw.items():
        pa = primary_analysis(raw_df, label)
        primary_list.append(pa)
        print(f"  - {label}: рядків = {pa['rows']:,}, стовпців = {pa['cols']}, "
              f"пропусків = {pa['missing_total']:,}, дублікатів = {pa['duplicates']:,}")

    # Завдання 3–4: очищення наборів та обчислення Revenue
    cleaned_sets: dict[str, pd.DataFrame] = {}
    prep_list = []
    print("\n[Завдання 3–4] Підготовка даних та розрахунок Revenue = Quantity * UnitPrice:")
    for label, raw_df in datasets_raw.items():
        cl_df, pst = prepare_dataset(raw_df, label)
        cleaned_sets[label] = cl_df
        prep_list.append(pst)
        print(f"  - {label}: скасованих = {pst['cancelled_transactions']:,} ({pst['cancelled_pct']}%), "
              f"після очищення = {pst['rows_after']:,} рядків")

    # Завдання 5: фільтрація записів із Revenue > mean(Revenue)
    filter_list = []
    print("\n[Завдання 5] Фільтрація записів за умовою Revenue > mean(Revenue):")
    for label, cl_df in cleaned_sets.items():
        fst = filter_above_mean(cl_df, label)
        filter_list.append(fst)
        print(f"  - {label}: середнє = {fst['mean_revenue']:.2f}, записів > середнього = "
              f"{fst['filtered_count']:,} ({fst['filtered_share_pct']:.2f}%), сума = {fst['filtered_revenue_sum']:,.2f}")

    # Завдання 6–7: групування за країнами та вивід Top-10
    main_df = cleaned_sets["Combined (2009-2011)"][["Revenue", "Country"]].copy()
    grouped_df, top10_table = group_and_top10(cleaned_sets["Combined (2009-2011)"])
    print(f"\n[Завдання 6–7] Групування за Country (усього країн: {len(grouped_df)}). Top-5 країн за Revenue:")
    for item in top10_table[:5]:
        print(f"    {item['rank']:>2d}. {item['country']:<20} | записів: {item['count']:>7,d} | "
              f"сума: {item['total_revenue']:>13,.2f} | середнє: {item['mean_revenue']:>8.2f}")

    N_REPEATS = 3  # кількість повторів для усереднення замірів часу

    # Завдання 8: базовий час послідовної обробки одним процесом
    seq_times = []
    seq_result = None
    for _ in range(N_REPEATS):
        t0 = time.perf_counter()
        seq_result = process_chunk(main_df, "Revenue", "Country")
        seq_times.append(time.perf_counter() - t0)
    t_seq = sum(seq_times) / len(seq_times)
    print(f"\n[Завдання 8] Послідовна обробка (1 процес): час T1 = {t_seq:.4f} с")
    print(f"             count = {seq_result['count']:,}, sum = {seq_result['sum']:,.2f}, "
          f"mean = {seq_result['mean']:.4f}, min = {seq_result['min']:.4f}, max = {seq_result['max']:,.2f}")

    # Завдання 9–12: паралельна обробка на 4 процесах, злиття та верифікація
    chunks_4 = split_dataframe(main_df, 4)
    with Pool(processes=4) as pool:
        pool.map(_warmup_worker, range(4))
        t4_0 = time.perf_counter()
        partial_4 = pool.starmap(process_chunk, [(ch, "Revenue", "Country") for ch in chunks_4])
        merged_4 = merge_chunk_results(partial_4)
        t4_demo = time.perf_counter() - t4_0

    verification = verify_results(seq_result, merged_4)
    print(f"\n[Завдання 9–11] Паралельна обробка на 4 процесах (розміри частин: {[len(c) for c in chunks_4]}): {t4_demo:.4f} с")
    print(f"[Завдання 12] Перевірка збігу послідовної та паралельної обробки: all_ok = {verification['all_ok']}")
    if verification["all_ok"]:
        print("              Висновок: Послідовний і паралельний алгоритми дають однаковий результат.")

    # Завдання 13: бенчмарк для p = 1, 2, 4, 8
    bench_rows = [
        {
            "processes": 1,
            "time_sec": t_seq,
            "cold_pool_time_sec": t_seq,
            "speedup": 1.0,
            "efficiency_pct": 100.0,
        }
    ]

    for p in [2, 4, 8]:
        chunks_p = split_dataframe(main_df, p)
        args_p = [(ch, "Revenue", "Country") for ch in chunks_p]

        t_cold_0 = time.perf_counter()
        with Pool(processes=p) as pool:
            # Замір холодного запуску разом зі створенням процесів у Windows
            _ = merge_chunk_results(pool.starmap(process_chunk, args_p))
            t_cold = time.perf_counter() - t_cold_0

            # Замір чистого часу обробки на активному пулі
            p_times = []
            for _ in range(N_REPEATS):
                tp_0 = time.perf_counter()
                part_res = pool.starmap(process_chunk, args_p)
                merged_p = merge_chunk_results(part_res)
                p_times.append(time.perf_counter() - tp_0)
            tp = sum(p_times) / len(p_times)

        chk = verify_results(seq_result, merged_p)
        assert chk["all_ok"], f"Розбіжність результатів для p={p}!"

        sp = t_seq / tp
        eff = (sp / p) * 100.0
        bench_rows.append({
            "processes": p,
            "time_sec": tp,
            "cold_pool_time_sec": t_cold,
            "speedup": sp,
            "efficiency_pct": eff,
        })

    print("\n[Завдання 13] Таблиця продуктивності (multiprocessing.Pool):")
    print("-" * 76)
    print(f"{'Процеси':>10} | {'Час, с':>12} | {'Speedup':>10} | {'Efficiency':>12} | {'З ініц. Pool, с':>16}")
    print("-" * 76)
    for r in bench_rows:
        print(f"{r['processes']:>10d} | {r['time_sec']:>12.4f} | {r['speedup']:>10.2f} | "
              f"{r['efficiency_pct']:>11.2f}% | {r['cold_pool_time_sec']:>16.4f}")
    print("-" * 76)

    # Завдання 14–15: збереження графіків, вибір оптимального p та експорт JSON
    build_charts(bench_rows, out_dir)

    best_speed_row = min(bench_rows, key=lambda r: r["time_sec"])
    print(f"\n[Завдання 15] Найменший час виконання досягнуто при p = {best_speed_row['processes']} "
          f"({best_speed_row['time_sec']:.4f} с, Speedup = {best_speed_row['speedup']:.2f}, "
          f"Efficiency = {best_speed_row['efficiency_pct']:.2f}%).")

    summary = {
        "cpu_count": cpu_total,
        "primary_analysis": primary_list,
        "preparation": prep_list,
        "filtering": filter_list,
        "countries_total": int(len(grouped_df)),
        "top10_countries": top10_table,
        "sequential_metrics": {
            "count": seq_result["count"],
            "sum": seq_result["sum"],
            "mean": seq_result["mean"],
            "min": seq_result["min"],
            "max": seq_result["max"],
        },
        "verification": verification,
        "benchmark": bench_rows,
        "optimal_processes": best_speed_row["processes"],
    }
    with open(os.path.join(out_dir, "lab2_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
