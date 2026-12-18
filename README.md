# Data Parallel Processing Platforms — Lab Work

Лабораторні роботи з дисципліни **«Платформи паралельної обробки даних»**.

## Структура репозиторію

| Папка | Лабораторна робота | Основні технології |
| :--- | :--- | :--- |
| [lab1/](./lab1) | **ЛР №1.** Дослідження ефективності послідовної та паралельної обробки даних у Python (Варіант №15) | concurrent.futures.ProcessPoolExecutor, 	ime, matplotlib |
| [lab2/](./lab2) | **ЛР №2.** Паралельна обробка наборів даних із використанням multiprocessing | multiprocessing.Pool, pandas, 
umpy |
| [lab3/](./lab3) | **ЛР №3.** Паралельна та асинхронна обробка незалежних задач | 	hreading, ThreadPoolExecutor, syncio |
| [lab4/](./lab4) | **ЛР №4.** Розподілена обробка великих даних із використанням Apache Spark | PySpark (SparkSession, DataFrame, RDD), pandas |
| [data/](./data) | Інструкція з розміщення датасету Online Retail II (online_retail_II.csv) | UCI ML Repository (ID 502) |

## Встановлення залежностей та запуск

`ash
pip install -r requirements.txt

python lab1/lab1.py
python lab2/lab2.py
python lab3/lab3.py
python lab4/lab4.py
`
*(Для ЛР №4 необхідна встановлена Java JRE/JDK 8 або 17 та Python 3.10–3.12 для pyspark==3.5.5.)*
