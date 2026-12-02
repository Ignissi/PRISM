# -*- coding: utf-8 -*-
"""
PRISM · проверка «а не за счёт ли типа клиента прирост?».

Вопрос эксперта: продукты почти есть только у клиентов (PROSPECT — 3 кредита на 81 тыс.),
значит модель может просто учиться «клиент / не клиент». Проверяем: обучаем как в
prism_model.py (на всех компаниях), а качество считаем ТОЛЬКО на действующих клиентах
(CL_TYPE == 'CLIENT') тестовой части. Там тип клиента одинаковый у всех — он не помогает.

Запуск:  python3 check_clients_only.py [папка_с_Uid_csv] [--quick]    (~7 мин, --quick ~3 мин)
Выход:   results/clients_only.csv
"""
import sys, os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from prism_common import load_all, fit_eval, metrics, CATS

ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
SEEDS = [0] if '--quick' in sys.argv else [0, 1, 2]
D = load_all(ARGS[0] if ARGS else 'data_raw')
U, B, G, groups = D['U'], D['B'], D['G'], D['groups']

cl = (U.CL_TYPE == 'CLIENT').values
y = U['CL_PRODUCT_LOA_MARK'].fillna(0).astype(int).values
XB = B.copy(); XG = B.join(G)
rows = []
for seed in SEEDS:
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(XB, groups=groups))
    for variant, X in [('профиль', XB), ('профиль + граф', XG)]:
        s, _ = fit_eval(X, y, tr, te, [c in CATS for c in X.columns])
        rows.append(dict(seed=seed, variant=variant,
                         pr_all=metrics(y[te], s)['pr_auc'],
                         pr_clients=metrics(y[te], s, cl[te])['pr_auc'],
                         prev_clients=float(y[te][cl[te]].mean()),      # = PR-AUC случайного порядка
                         n_clients=int(cl[te].sum())))
        print(rows[-1], flush=True)

os.makedirs('results', exist_ok=True)
r = pd.DataFrame(rows); r.to_csv('results/clients_only.csv', index=False)
print(r.groupby('variant')[['pr_all', 'pr_clients', 'prev_clients']].mean().round(3).to_string())
