# -*- coding: utf-8 -*-
"""
PRISM · те же признаки графа на SQL и на PySpark — и сверка с pandas.

Зачем: в банке витрина признаков считается не в pandas на ноутбуке, а SQL-запросом
(Hadoop/Greenplum/Oracle) или Spark-джобой по всей истории РКО. Здесь — 12 признаков
«по сторонам графа» (in_/out_: amt, cnt, deg, hhi, top1, intra_sh) тремя способами,
и проверка, что все три дают одно и то же на реальной выгрузке кейса.

Запуск:  python3 prism_sql_spark.py [папка_с_Uid_csv] [--no-spark]     (~3–5 мин; Spark нужен Java 17+)
Выход:   results/sql_spark_check.json — максимальное расхождение с pandas по каждому признаку
"""
import sys, os, json, time, sqlite3
import numpy as np, pandas as pd
from prism_common import load_companies, load_payments, graph_features

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
R = (ARGS[0] if ARGS else 'data_raw').rstrip('/') + '/'
SIDE = ['amt', 'cnt', 'deg', 'hhi', 'top1', 'intra_sh']
COLS = [f'{s}_{k}' for s in ('out', 'in') for k in SIDE]

# ------------------------------------------------------------------ SQL: витрина признаков
SQL_SIDE = """
-- Признаки одной стороны графа. {key} — чья сторона (dst = «кто платит мне», src = «кому плачу я»),
-- {other} — контрагент. Переводы самому себе исключены заранее (WHERE src <> dst).
WITH e AS (
    SELECT p.src, p.dst, p.amt, p.cnt,
           CASE WHEN cs.grp IS NOT NULL AND cs.grp = cd.grp THEN 1 ELSE 0 END AS intra   -- платёж внутри своей группы
    FROM pay p
    LEFT JOIN comp cs ON cs.id = p.src
    LEFT JOIN comp cd ON cd.id = p.dst
    WHERE p.src <> p.dst
),
s AS (
    SELECT {key} AS company, {other} AS cp, amt, cnt, intra,
           amt * 1.0 / SUM(amt) OVER (PARTITION BY {key}) AS sh       -- доля контрагента в обороте компании
    FROM e
)
SELECT company,
       LN(1 + SUM(amt))                          AS {pref}_amt,      -- объём, в логарифме
       LN(1 + SUM(cnt))                          AS {pref}_cnt,      -- число платежей
       COUNT(DISTINCT cp)                        AS {pref}_deg,      -- число контрагентов
       SUM(sh * sh)                              AS {pref}_hhi,      -- индекс Херфиндаля
       MAX(sh)                                   AS {pref}_top1,     -- доля крупнейшего
       SUM(amt * intra) * 1.0 / SUM(amt)         AS {pref}_intra_sh  -- доля своей группы
FROM s
GROUP BY company
"""


def run_sql(u, p_all):
    con = sqlite3.connect(':memory:')
    p_all[['src', 'dst', 'amt', 'cnt']].to_sql('pay', con, index=False)
    pd.DataFrame({'id': u.index, 'grp': u.GROUP_ID.where(u.GROUP_ID != 'group_NAN').values}).to_sql('comp', con, index=False)
    con.execute('CREATE INDEX ic ON comp(id)')
    out = pd.read_sql(SQL_SIDE.format(key='src', other='dst', pref='out'), con).set_index('company')
    inn = pd.read_sql(SQL_SIDE.format(key='dst', other='src', pref='in'), con).set_index('company')
    return out.join(inn, how='outer')


def run_spark(u, p_all):
    from pyspark.sql import SparkSession, functions as F, Window
    spark = (SparkSession.builder.master('local[2]').appName('prism').config('spark.driver.memory', '3g')
             .config('spark.sql.shuffle.partitions', '8').getOrCreate())
    spark.sparkContext.setLogLevel('ERROR')
    pay = spark.createDataFrame(p_all[['src', 'dst', 'amt', 'cnt']])
    # ВАЖНО: NaN из pandas в Spark — это НЕ NULL. Без явного None компании без группы получали grp = 'NaN',
    # «совпадали» друг с другом, и intra_sh уезжал до 1. Поэтому NaN → None и явная схема.
    grp = [g if isinstance(g, str) and g != 'group_NAN' else None for g in u.GROUP_ID.values]
    comp = spark.createDataFrame(list(zip(u.index.tolist(), grp)), 'id string, grp string')
    e = (pay.filter(F.col('src') != F.col('dst'))
         .join(comp.withColumnRenamed('id', 'src').withColumnRenamed('grp', 'gs'), 'src', 'left')
         .join(comp.withColumnRenamed('id', 'dst').withColumnRenamed('grp', 'gd'), 'dst', 'left')
         # ВАЖНО: true AND NULL = NULL (трёхзначная логика SQL). Если у получателя нет группы, сравнение даёт NULL,
         # сумма по NULL — NULL, и intra_sh пропадал. when/otherwise = CASE WHEN ... ELSE 0 — как в SQL-версии.
         .withColumn('intra', F.when(F.col('gs').isNotNull() & (F.col('gs') == F.col('gd')), 1).otherwise(0)))

    def side(key, other, pref):
        w = Window.partitionBy(key)
        s = e.withColumn('sh', F.col('amt') / F.sum('amt').over(w))
        return (s.groupBy(F.col(key).alias('company'))
                .agg(F.log1p(F.sum('amt')).alias(f'{pref}_amt'),
                     F.log1p(F.sum('cnt')).alias(f'{pref}_cnt'),
                     F.countDistinct(other).alias(f'{pref}_deg'),
                     F.sum(F.col('sh') ** 2).alias(f'{pref}_hhi'),
                     F.max('sh').alias(f'{pref}_top1'),
                     (F.sum(F.col('amt') * F.col('intra')) / F.sum('amt')).alias(f'{pref}_intra_sh')))

    res = side('src', 'dst', 'out').join(side('dst', 'src', 'in'), 'company', 'outer').toPandas().set_index('company')
    spark.stop()
    return res


if __name__ == '__main__':
    t0 = time.time()
    u, _ = load_companies(R)
    p, self_pay, p_all = load_payments(R)
    f = pd.read_csv(R + 'Fid_Uid_link.csv', sep=';', encoding='cp1251')
    G, *_ = graph_features(u, p, self_pay, f)
    ref = G[COLS].dropna(how='all')
    report = {}
    engines = [('sql', run_sql)] + ([] if '--no-spark' in sys.argv else [('spark', run_spark)])
    for name, fn in engines:
        t = time.time(); X = fn(u, p_all).reindex(ref.index)[COLS].astype(float)
        diff = (X - ref).abs().max().round(10).to_dict()
        nm = (X.isna() != ref.isna()).sum()                                  # пропуск в одном движке, а в другом — число
        nan_mismatch = int(nm.sum())
        if nan_mismatch:
            print('расхождения пропусков по признакам:', nm[nm > 0].to_dict())
            c = nm.idxmax(); bad = X.index[X[c].isna() != ref[c].isna()][:3]
            print(pd.DataFrame({'движок': X.loc[bad, c], 'pandas': ref.loc[bad, c]}))
        report[name] = dict(seconds=round(time.time() - t), companies=int(X.notna().any(axis=1).sum()),
                            max_abs_diff=diff, nan_mismatch=nan_mismatch,
                            all_match=bool(max(diff.values()) < 1e-6 and nan_mismatch == 0))
        print(name, report[name], flush=True)
    os.makedirs('results', exist_ok=True)
    json.dump(report, open('results/sql_spark_check.json', 'w'), ensure_ascii=False, indent=1)
    print(f'готово за {time.time() - t0:.0f} c')
