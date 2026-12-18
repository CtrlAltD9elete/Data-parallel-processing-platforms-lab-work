# -*- coding: utf-8 -*-
"""
Лабораторна робота №4
Розподілена обробка великих даних із використанням Apache Spark (PySpark)
Набір даних: online_retail_II.csv
"""

import json
import math
import os
import sys
import time

# Фіксація інтерпретатора Python та JAVA_HOME для драйвера й RDD-воркерів
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
if not os.environ.get("JAVA_HOME") and os.path.exists(r"C:\Program Files\Java\jre1.8.0_471"):
    os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jre1.8.0_471"

# Коректне скидання буфера Winsock при завершенні RDD-воркера на Windows
if os.name == "nt":
    _fix_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_win_pyspark_fix")
    os.makedirs(_fix_dir, exist_ok=True)
    _sc_path = os.path.join(_fix_dir, "sitecustomize.py")
    if not os.path.exists(_sc_path):
        with open(_sc_path, "w", encoding="utf-8") as _f:
            _f.write(
                "import os, atexit\n"
                "if 'PYTHON_WORKER_FACTORY_PORT' in os.environ:\n"
                "    import pyspark.java_gateway as jg\n"
                "    _orig = jg.local_connect_and_auth\n"
                "    def _patched(*a, **kw):\n"
                "        sf, sk = _orig(*a, **kw)\n"
                "        @atexit.register\n"
                "        def _flush(sf=sf, sk=sk):\n"
                "            try:\n"
                "                sf.flush(); sf.close(); sk.close()\n"
                "            except Exception:\n"
                "                pass\n"
                "        return sf, sk\n"
                "    jg.local_connect_and_auth = _patched\n"
            )
    os.environ["PYTHONPATH"] = _fix_dir + os.pathsep + os.environ.get("PYTHONPATH", "")

import matplotlib
matplotlib.use("Agg")  # рендеринг графіків без GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType


PARTITION_COUNTS = [1, 2, 4, 8, 12, 16, 32]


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


def build_charts(part_bench: list[dict], comparison: dict, out_dir: str) -> None:
    """Побудова графіків впливу кількості партицій та порівняння Pandas vs PySpark."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False

    # Графік 1: час виконання залежно від кількості Partition
    parts = [r["partitions"] for r in part_bench]
    times = [r["time_sec"] for r in part_bench]

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=200)
    ax.plot(range(len(parts)), times, marker="o", linewidth=2.2, markersize=7, color="#1f5aa6",
            label="Час виконання групування та агрегації")
    for idx, t in enumerate(times):
        ax.annotate(f"{t:.4f} с", (idx, t), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set_title("Вплив кількості Partition на час виконання операції в Apache Spark", fontsize=11.5, pad=12)
    ax.set_xlabel("Кількість партицій (Partitions)", fontsize=11)
    ax.set_ylabel("Час виконання, с", fontsize=11)
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([str(p) for p in parts])
    ax.set_ylim(0, max(times) * 1.2)
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_partitions_time.png"))
    plt.close(fig)

    # Графік 2: порівняння швидкодії Pandas і PySpark
    categories = [
        "Повний цикл\n(читання CSV + очищення + агрегація)",
        "Аналітична агрегація\nна підготовленому DataFrame",
    ]
    pandas_vals = [comparison["pandas_full_sec"], comparison["pandas_agg_sec"]]
    spark_vals = [comparison["pyspark_full_sec"], comparison["pyspark_agg_sec"]]

    x = np.arange(len(categories))
    width = 0.32
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=200)
    b1 = ax.bar(x - width / 2, pandas_vals, width, label="Pandas (in-memory, 1 процес)", color="#2b8a3e")
    b2 = ax.bar(x + width / 2, spark_vals, width, label="PySpark (local[*], JVM + DAG)", color="#d95f02")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.4f} с", (bar.get_x() + bar.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9.5)
    ax.set_title("Порівняння часу обробки набору Online Retail II у Pandas та PySpark", fontsize=11.5, pad=12)
    ax.set_ylabel("Час виконання, с", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, max(max(pandas_vals), max(spark_vals)) * 1.2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.55)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_pandas_vs_pyspark.png"))
    plt.close(fig)


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = resolve_csv_path()

    print("=" * 78)
    print("ЛАБОРАТОРНА РОБОТА №4")
    print("Розподілена обробка великих даних із використанням Apache Spark (PySpark)")
    print("=" * 78)

    # Завдання 1: ініціалізація SparkSession у локальному режимі
    spark = (
        SparkSession.builder
        .appName("Lab4_OnlineRetailII_Distributed")
        .master("local[*]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "12")
        .config("spark.driver.memory", "2g")
        .config("spark.python.worker.reuse", "true")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    # Зчитування основних параметрів сесії
    sc = spark.sparkContext
    session_info = {
        "spark_version": spark.version,
        "app_name": sc.appName,
        "master": sc.master,
        "default_parallelism": sc.defaultParallelism,
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
        "driver_memory": spark.conf.get("spark.driver.memory"),
        "python_ver": sys.version.split()[0],
    }
    print("[Завдання 1] Створено SparkSession:")
    for k, v in session_info.items():
        print(f"             {k}: {v}")

    # Завдання 2: завантаження CSV у Spark DataFrame та аналіз структури
    t_load0 = time.perf_counter()
    raw_sdf = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(csv_path)
    )
    if "Price" in raw_sdf.columns and "UnitPrice" not in raw_sdf.columns:
        raw_sdf = raw_sdf.withColumnRenamed("Price", "UnitPrice")
    if "Customer ID" in raw_sdf.columns and "CustomerID" not in raw_sdf.columns:
        raw_sdf = raw_sdf.withColumnRenamed("Customer ID", "CustomerID")

    raw_rows = raw_sdf.count()
    raw_cols = len(raw_sdf.columns)
    raw_dtypes = raw_sdf.dtypes
    t_load_spark = time.perf_counter() - t_load0

    # Підрахунок пропущених значень по кожному стовпцю
    missing_exprs = [
        F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)).alias(c)
        for c in raw_sdf.columns
    ]
    missing_row = raw_sdf.select(missing_exprs).collect()[0].asDict()
    missing_counts = {k: int(v) for k, v in missing_row.items()}

    print(f"\n[Завдання 2] Завантажено набір у Spark DataFrame за {t_load_spark:.4f} с:")
    print(f"             Записів = {raw_rows:,}, стовпців = {raw_cols}")
    print(f"             Типи даних: {raw_dtypes}")
    print(f"             Пропущені значення: {missing_counts}")

    # Завдання 3: типізація, фільтрація аномалій, видалення дублікатів і створення Revenue
    t_prep0 = time.perf_counter()
    clean_sdf = (
        raw_sdf
        .withColumn("Invoice", F.col("Invoice").cast("string"))
        .withColumn("Quantity", F.col("Quantity").cast(IntegerType()))
        .withColumn("UnitPrice", F.col("UnitPrice").cast(DoubleType()))
        .withColumn("CustomerID", F.col("CustomerID").cast(DoubleType()).cast(IntegerType()))
        .withColumn("InvoiceDate", F.to_timestamp(F.col("InvoiceDate")))
        .filter(
            (~F.col("Invoice").startswith("C"))
            & (F.col("Quantity") > 0)
            & (F.col("UnitPrice") > 0)
            & F.col("Description").isNotNull()
            & F.col("InvoiceDate").isNotNull()
        )
        .dropDuplicates()
        .withColumn("Revenue", F.col("Quantity") * F.col("UnitPrice"))
        .cache()  # кешування в RAM для повторних запитів
    )
    clean_rows = clean_sdf.count()
    t_prep_spark = time.perf_counter() - t_prep0
    print(f"\n[Завдання 3] Після очищення та формування стовпця Revenue: {clean_rows:,} записів ({t_prep_spark:.4f} с)")

    # Завдання 4: вибірка стовпців select() і фільтрація записів filter()
    selected_uk_high = (
        clean_sdf
        .select("Invoice", "StockCode", "Description", "Country", "Quantity", "UnitPrice", "Revenue")
        .filter((F.col("Country") == "United Kingdom") & (F.col("Revenue") > 100.0))
    )
    uk_high_count = selected_uk_high.count()

    intl_wholesale = (
        clean_sdf
        .select("Invoice", "Country", "Description", "Quantity", "UnitPrice", "Revenue")
        .filter((F.col("Country") != "United Kingdom") & (F.col("Quantity") >= 100))
    )
    intl_wholesale_count = intl_wholesale.count()
    sample_filtered = [
        {
            "Invoice": r["Invoice"],
            "Country": r["Country"],
            "Description": str(r["Description"])[:36],
            "Quantity": int(r["Quantity"]),
            "Revenue": round(float(r["Revenue"]), 2),
        }
        for r in intl_wholesale.orderBy(F.desc("Revenue")).limit(5).collect()
    ]
    print(f"\n[Завдання 4] Фільтрація та вибірка:")
    print(f"             - UK із Revenue > 100: {uk_high_count:,} записів")
    print(f"             - Міжнародні замовлення з Quantity >= 100: {intl_wholesale_count:,} записів")

    # Завдання 5: агрегація продажів за товарами, клієнтами та країнами
    top_products = [
        {
            "StockCode": str(r["StockCode"]),
            "Description": str(r["Description"]),
            "tx_count": int(r["tx_count"]),
            "units_sold": int(r["units_sold"]),
            "total_revenue": round(float(r["total_revenue"]), 2),
        }
        for r in (
            clean_sdf.groupBy("StockCode", "Description")
            .agg(
                F.count("*").alias("tx_count"),
                F.sum("Quantity").alias("units_sold"),
                F.sum("Revenue").alias("total_revenue"),
            )
            .orderBy(F.desc("total_revenue"))
            .limit(5)
            .collect()
        )
    ]

    top_customers = [
        {
            "CustomerID": int(r["CustomerID"]),
            "tx_count": int(r["tx_count"]),
            "total_revenue": round(float(r["total_revenue"]), 2),
            "avg_revenue": round(float(r["avg_revenue"]), 2),
        }
        for r in (
            clean_sdf.filter(F.col("CustomerID").isNotNull())
            .groupBy("CustomerID")
            .agg(
                F.count("*").alias("tx_count"),
                F.sum("Revenue").alias("total_revenue"),
                F.avg("Revenue").alias("avg_revenue"),
            )
            .orderBy(F.desc("total_revenue"))
            .limit(5)
            .collect()
        )
    ]

    top_countries = [
        {
            "Country": str(r["Country"]),
            "tx_count": int(r["tx_count"]),
            "total_revenue": round(float(r["total_revenue"]), 2),
            "avg_revenue": round(float(r["avg_revenue"]), 2),
        }
        for r in (
            clean_sdf.groupBy("Country")
            .agg(
                F.count("*").alias("tx_count"),
                F.sum("Revenue").alias("total_revenue"),
                F.avg("Revenue").alias("avg_revenue"),
            )
            .orderBy(F.desc("total_revenue"))
            .limit(10)
            .collect()
        )
    ]
    print("\n[Завдання 5] Групування та агрегація:")
    print(f"             Top-1 товар за виручкою: {top_products[0]}")
    print(f"             Top-1 клієнт за виручкою: {top_customers[0]}")
    print(f"             Top-1 країна за виручкою: {top_countries[0]}")

    # Завдання 6: аналіз кількості та наповненості партицій (repartition vs coalesce)
    initial_partitions = clean_sdf.rdd.getNumPartitions()
    df_rep8 = clean_sdf.repartition(8)
    repart_8_sizes = [
        int(r["count"])
        for r in df_rep8.groupBy(F.spark_partition_id().alias("pid")).count().orderBy("pid").collect()
    ]
    df_coal2 = clean_sdf.coalesce(2)
    coalesce_2_sizes = [
        int(r["count"])
        for r in df_coal2.groupBy(F.spark_partition_id().alias("pid")).count().orderBy("pid").collect()
    ]
    print(f"\n[Завдання 6] Початкова кількість партицій DataFrame: {initial_partitions}")
    print(f"             Кількість партицій після repartition(8): {df_rep8.rdd.getNumPartitions()}, розміри: {repart_8_sizes}")
    print(f"             Кількість партицій після coalesce(2): {df_coal2.rdd.getNumPartitions()}, розміри: {coalesce_2_sizes}")

    # Завдання 7: низькорівнева обробка RDD (filter -> map -> reduce)
    RDD_LIMIT = 50_000
    t_rdd0 = time.perf_counter()
    subset_rows = clean_sdf.select("Country", "Quantity", "Revenue").limit(RDD_LIMIT)
    subset_rdd = subset_rows.rdd.coalesce(4)
    filtered_rdd = subset_rdd.filter(lambda row: float(row["Revenue"]) >= 20.0)
    mapped_rdd = filtered_rdd.map(lambda row: (float(row["Revenue"]), 1, int(row["Quantity"])))
    total_rev_rdd, cnt_rdd, qty_rdd = mapped_rdd.reduce(
        lambda a, b: (a[0] + b[0], a[1] + b[1], a[2] + b[2])
    )
    t_rdd = time.perf_counter() - t_rdd0
    print(f"\n[Завдання 7] Обробка через RDD ({RDD_LIMIT:,} записів, filter Revenue >= 20 -> map -> reduce):")
    print(f"             Відібрано записів = {cnt_rdd:,}, сума Revenue = {total_rev_rdd:,.2f}, "
          f"одиниць товару = {qty_rdd:,} ({t_rdd:.4f} с)")

    # Завдання 8: демонстрація Lazy Evaluation (побудова плану vs виконання Action)
    t_lazy0 = time.perf_counter()
    lazy_pipeline = (
        clean_sdf
        .filter(F.col("Revenue") > 15.0)                     # transformation
        .select("Country", "Quantity", "Revenue")            # transformation
        .withColumn("TaxedRevenue", F.col("Revenue") * 1.2)  # transformation
        .groupBy("Country")                                  # transformation
        .agg(F.count("*").alias("cnt"), F.sum("TaxedRevenue").alias("sum_taxed"))
        .orderBy(F.desc("sum_taxed"))                        # transformation
    )
    t_transformation_build = time.perf_counter() - t_lazy0

    t_act0 = time.perf_counter()
    action_rows = lazy_pipeline.collect()                    # action (запуск DAG)
    t_action_exec = time.perf_counter() - t_act0
    print(f"\n[Завдання 8] Lazy Evaluation:")
    print(f"             Час побудови ланцюжка із 6 Transformation (без обчислень): {t_transformation_build * 1000:.3f} мс")
    print(f"             Час виконання Action collect() ({len(action_rows)} груп): {t_action_exec * 1000:.3f} мс")

    # Завдання 9: порівняння швидкодії ідентичного запиту в Pandas та PySpark
    t_pd_full0 = time.perf_counter()
    pdf_raw = pd.read_csv(csv_path, low_memory=False).rename(columns={"Price": "UnitPrice", "Customer ID": "CustomerID"})
    pdf_raw["InvoiceDate"] = pd.to_datetime(pdf_raw["InvoiceDate"], errors="coerce")
    pdf_raw["Quantity"] = pd.to_numeric(pdf_raw["Quantity"], errors="coerce")
    pdf_raw["UnitPrice"] = pd.to_numeric(pdf_raw["UnitPrice"], errors="coerce")
    pdf_clean = pdf_raw[
        (~pdf_raw["Invoice"].astype(str).str.startswith("C", na=False))
        & (pdf_raw["Quantity"] > 0)
        & (pdf_raw["UnitPrice"] > 0)
        & (pdf_raw["Description"].notna())
        & (pdf_raw["InvoiceDate"].notna())
    ].drop_duplicates().copy()
    pdf_clean["Revenue"] = pdf_clean["Quantity"] * pdf_clean["UnitPrice"]

    # Чиста групова агрегація в Pandas
    t_pd_agg0 = time.perf_counter()
    pd_grouped = (
        pdf_clean.groupby("Country", as_index=False)
        .agg(
            tx_count=("Revenue", "count"),
            total_revenue=("Revenue", "sum"),
            avg_revenue=("Revenue", "mean"),
            max_qty=("Quantity", "max"),
        )
        .sort_values("total_revenue", ascending=False)
    )
    t_pd_agg = time.perf_counter() - t_pd_agg0
    t_pd_full = time.perf_counter() - t_pd_full0

    # Та сама агрегація у PySpark
    t_sp_agg0 = time.perf_counter()
    sp_grouped = (
        clean_sdf.groupBy("Country")
        .agg(
            F.count("Revenue").alias("tx_count"),
            F.sum("Revenue").alias("total_revenue"),
            F.avg("Revenue").alias("avg_revenue"),
            F.max("Quantity").alias("max_qty"),
        )
        .orderBy(F.desc("total_revenue"))
        .collect()
    )
    t_sp_agg = time.perf_counter() - t_sp_agg0
    t_sp_full = t_load_spark + t_prep_spark + t_sp_agg

    pd_total_rev = float(pd_grouped["total_revenue"].sum())
    sp_total_rev = float(sum(r["total_revenue"] for r in sp_grouped))
    rev_match = math.isclose(pd_total_rev, sp_total_rev, rel_tol=1e-6)

    comparison = {
        "pandas_full_sec": t_pd_full,
        "pandas_agg_sec": t_pd_agg,
        "pyspark_full_sec": t_sp_full,
        "pyspark_agg_sec": t_sp_agg,
        "pandas_countries": int(len(pd_grouped)),
        "pyspark_countries": int(len(sp_grouped)),
        "pandas_total_rev": pd_total_rev,
        "pyspark_total_rev": sp_total_rev,
        "revenue_match": rev_match,
    }
    print(f"\n[Завдання 9] Порівняння Pandas vs PySpark:")
    print(f"             Повний цикл: Pandas = {t_pd_full:.4f} с | PySpark = {t_sp_full:.4f} с")
    print(f"             Чиста агрегація: Pandas = {t_pd_agg:.4f} с | PySpark = {t_sp_agg:.4f} с | Збіг сум = {rev_match}")

    # Завдання 10: бенчмарк часу виконання залежно від кількості Partition
    part_bench = []
    N_REP = 3
    for n_part in PARTITION_COUNTS:
        repart_df = clean_sdf.repartition(n_part).cache()
        _ = repart_df.count()  # попередня матеріалізація розбиття в кеші

        dts = []
        for _ in range(N_REP):
            tp0 = time.perf_counter()
            _ = (
                repart_df
                .filter(F.col("Revenue") > 5.0)
                .groupBy("Country", "StockCode")
                .agg(F.count("*").alias("cnt"), F.sum("Revenue").alias("rev"))
                .orderBy(F.desc("rev"))
                .limit(20)
                .collect()
            )
            dts.append(time.perf_counter() - tp0)
        repart_df.unpersist()

        avg_dt = sum(dts) / len(dts)
        part_bench.append({
            "partitions": n_part,
            "time_sec": avg_dt,
        })

    t_p1 = part_bench[0]["time_sec"]
    for row in part_bench:
        row["speedup_vs_1"] = t_p1 / row["time_sec"]

    print("\n[Завдання 10] Експеримент із кількістю Partition у Apache Spark:")
    print("-" * 56)
    print(f"{'Partitions':>12} | {'Час виконання, с':>18} | {'Відносно 1 part':>18}")
    print("-" * 56)
    for row in part_bench:
        print(f"{row['partitions']:>12d} | {row['time_sec']:>18.4f} | {row['speedup_vs_1']:>17.2f}x")
    print("-" * 56)

    # Збереження графіків і результатів у JSON
    build_charts(part_bench, comparison, out_dir)

    best_part = min(part_bench, key=lambda r: r["time_sec"])
    summary = {
        "session_info": session_info,
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "raw_dtypes": raw_dtypes,
        "missing_counts": missing_counts,
        "clean_rows": clean_rows,
        "load_sec": t_load_spark,
        "prep_sec": t_prep_spark,
        "uk_high_count": uk_high_count,
        "intl_wholesale_count": intl_wholesale_count,
        "sample_filtered": sample_filtered,
        "top_products": top_products,
        "top_customers": top_customers,
        "top_countries": top_countries,
        "initial_partitions": initial_partitions,
        "repart_8_sizes": repart_8_sizes,
        "coalesce_2_sizes": coalesce_2_sizes,
        "rdd_experiment": {
            "input_limit": RDD_LIMIT,
            "filtered_count": cnt_rdd,
            "filtered_revenue": total_rev_rdd,
            "filtered_qty": qty_rdd,
            "time_sec": t_rdd,
        },
        "lazy_eval": {
            "transformation_build_ms": t_transformation_build * 1000.0,
            "action_exec_ms": t_action_exec * 1000.0,
            "result_groups": len(action_rows),
        },
        "comparison": comparison,
        "partition_benchmark": part_bench,
        "optimal_partitions": best_part["partitions"],
    }
    with open(os.path.join(out_dir, "lab4_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    spark.stop()


if __name__ == "__main__":
    main()
