# Лабораторна робота №4 — Розподілена обробка великих даних із Apache Spark

Обробка набору `online_retail_II.csv` у середовищі `PySpark`: операції над `Spark DataFrame` та `RDD` (`filter`, `map`, `reduce`), дослідження `repartition` / `coalesce`, принцип `Lazy Evaluation`, порівняння `Pandas` vs `PySpark` та вплив кількості `Partition` (`1..32`).

## Запуск

```bash
cd lab4
python lab4.py
```

## Графіки результатів

![fig1_partitions_time.png](./fig1_partitions_time.png)

![fig2_pandas_vs_pyspark.png](./fig2_pandas_vs_pyspark.png)
