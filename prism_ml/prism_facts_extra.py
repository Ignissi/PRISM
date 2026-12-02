# -*- coding: utf-8 -*-
"""
PRISM · дополнительные факты о данных (то, что звучало в ответах на вопросы).

Запуск:  python3 prism_facts_extra.py [папка_с_Uid_csv]     (≈2–3 минуты)
Выход:   results/facts_extra.json
"""
import sys, json
import numpy as np, pandas as pd
from prism_common import load_all, TARGETS

R = (sys.argv[1] if len(sys.argv) > 1 else 'data_raw')
D = load_all(R)
u, U, p, p_all, G, seg = D['u'], D['U'], D['p'], D['p_all'], D['G'], D['seg']
out = {}

# --- 1. Размеры графа ---------------------------------------------------------
out['строк_платежей_всего'] = int(len(p_all))
out['из_них_переводы_себе_строк'] = int((p_all.src == p_all.dst).sum())
out['доля_переводов_себе_по_строкам'] = round(float((p_all.src == p_all.dst).mean()), 3)
out['доля_переводов_себе_по_сумме'] = round(float(p_all.loc[p_all.src == p_all.dst, 'amt'].sum() / p_all.amt.sum()), 3)
out['рёбер_без_переводов_себе'] = int(len(p))
out['узлов_с_платежами'] = int(len(U))
out['из_них_не_клиенты'] = int((U.CL_TYPE != 'CLIENT').sum())
out['CL_TYPE_распределение'] = U.CL_TYPE.value_counts().to_dict()
out['топ12_отраслей_ОКВЭД2_по_сумме_выплат'] = [str(x) for x in D['top_ok']]

# --- 2. Цели: сколько «да» --------------------------------------------------------
for name, col in TARGETS.items():
    y = U[col].fillna(0).astype(float) > 0
    out[f'цель_{name}'] = dict(да=int(y.sum()), доля=round(float(y.mean()), 4),
                               по_типу_клиента={k: int(v) for k, v in y.groupby(U.CL_TYPE).sum().items()})
fy = U.FACTORING_MARK.fillna(0).astype(float) > 0
out['факторинг_флаг_да'] = int(fy.sum())
pr = pd.read_csv(R.rstrip('/') + '/Uid_product.csv', sep=';', encoding='cp1251')
pr.columns = [c.lower() for c in pr.columns]
fact_deals = pr[pr['product'].astype(str).str.contains('актор', case=False)]
out['факторинг_компаний_со_сделкой_в_Uid_product'] = int(fact_deals['synthetic_u'].nunique())
out['из_них_с_флагом_FACTORING_MARK'] = int(u.reindex(fact_deals['synthetic_u'].unique()).FACTORING_MARK.fillna(0).astype(float).gt(0).sum())

# --- 3. Сегмент: зависимость от одного плательщика и кредит ------------------------
S = U[seg]
in_top1 = G.loc[S.index, 'in_top1']
cl = S.CL_TYPE == 'CLIENT'
dep = in_top1 >= 0.5
loa = S.CL_PRODUCT_LOA_MARK.fillna(0).astype(float) > 0
out['клиенты_сегмента_кредит_если_зависимы(>=50%)'] = round(float(loa[cl & dep].mean()), 3)
out['клиенты_сегмента_кредит_если_не_зависимы'] = round(float(loa[cl & ~dep & in_top1.notna()].mean()), 3)
# то же по всему сегменту (клиенты + проспекты + бывшие) — так считалось в старых заметках: 11% против 19%
out['весь_сегмент_кредит_если_зависимы(>=50%)'] = round(float(loa[dep].mean()), 3)
out['весь_сегмент_кредит_если_не_зависимы'] = round(float(loa[~dep & in_top1.notna()].mean()), 3)

# --- 4. Казначейские центры в сегменте ------------------------------------------
tc = G.loc[S.index, 'is_treasury'] == 1
out['казначейских_центров_в_сегменте'] = int(tc.sum())
ing = S.GROUP_ID != 'group_NAN'
for name, col in TARGETS.items():
    y = S[col].fillna(0).astype(float) > 0
    a, b = float(y[tc & ing].mean()), float(y[~tc & ing].mean())
    out[f'{name}_у_центров_против_остальных_в_группах'] = [round(a, 4), round(b, 4), round(a / b, 2)]
# старая цифра «×1,38» считалась по СДЕЛКАМ (Uid_product), а не по флагам: кредиты, поточное кредитование,
# гарантии, факторинг, лизинг — «есть хоть одна кредитная сделка»
CREDIT_DEALS = ['КРЕДИТЫ', 'ПОТОЧНОЕ КРЕДИТОВАНИЕ', 'ГАРАНТИИ', 'ФАКТОРИНГ', 'ЛИЗИНГ']
has_deal = S.index.isin(set(pr.loc[pr['product'].isin(CREDIT_DEALS), 'synthetic_u']))
a, b = float(has_deal[tc.values].mean()), float(has_deal[~tc.values].mean())
out['кредитные_сделки_у_центров_против_остальных'] = [round(a, 4), round(b, 4), round(a / b, 2)]

# --- 5. Группы: депозит у одного юрлица, кредит у другого --------------------------
gm = u[u.GROUP_ID.isin(S.loc[ing, 'GROUP_ID'].unique())]
sz = gm.groupby('GROUP_ID').size()
multi = sz[sz >= 2].index
gm = gm[gm.GROUP_ID.isin(multi)]
dep_ = gm.CL_PRODUCT_DEP_MARK.fillna(0).astype(float) > 0
loa_ = gm.CL_PRODUCT_LOA_MARK.fillna(0).astype(float) > 0
gd = dep_.groupby(gm.GROUP_ID).any(); gl = loa_.groupby(gm.GROUP_ID).any(); gb = (dep_ & loa_).groupby(gm.GROUP_ID).any()
out['групп_сегмента_из_2+'] = int(len(multi))
out['групп_где_в_группе_есть_и_депозит_и_кредит'] = int((gd & gl).sum())                 # старые «10%»
out['доля_групп_с_депозитом_и_кредитом'] = round(float((gd & gl).mean()), 3)
out['из_них_строго_разнесены(ни_у_кого_нет_обоих)'] = int((gd & gl & ~gb).sum())          # 825

# --- 6. «Близнецы»: одинаковая анкета, разная зависимость -------------------------
def twins(T, key):
    pairs = diff04 = 0
    for _, g in T.groupby(key):
        if len(g) < 2: continue
        r = g.REVENUE_COMPANY.values; t = g.top1.values
        o = np.argsort(r); r, t = r[o], t[o]
        hi = np.searchsorted(r, r * 1.15, side='right')       # пары, где большая выручка ≤ 1,15 × меньшей
        for i in range(len(r)):
            js = np.arange(i + 1, hi[i])
            if len(js):
                pairs += len(js); diff04 += int((np.abs(t[js] - t[i]) >= 0.4).sum())
    return int(pairs), int(diff04), round(diff04 / max(pairs, 1), 3)

T = S.assign(okv=S.MAINOKVED_CODE.astype(str), top1=in_top1).dropna(subset=['top1', 'REVENUE_COMPANY'])
T = T[T.REVENUE_COMPANY > 0]
out['близнецы(полный ОКВЭД, регион, выручка ±15%)'] = twins(T, ['okv', 'REGION'])           # основной вариант
out['близнецы(ОКВЭД до подкласса XX.XX, регион, ±15%)'] = twins(T.assign(okv=T.okv.str[:5]), ['okv', 'REGION'])
out['близнецы(полный ОКВЭД, регион, город, ±15%)'] = twins(T, ['okv', 'REGION', 'CITY'])

# --- 7. Связи через физлиц и группы -------------------------------------------------
per_f = D['f'].groupby('SYNTHETIC_F').SYNTHETIC_U.nunique()
out['физлиц_с_2+_компаниями_доля'] = round(float((per_f >= 2).mean()), 3)
out['сегмент_связан_через_физлицо_с_другой_компанией'] = round(float((G.loc[S.index, 'person_max_deg'] >= 2).mean()), 3)
out['сегмент_в_группах_из_2+'] = round(float((G.loc[S.index, 'group_size'] >= 2).mean()), 3)

json.dump(out, open('results/facts_extra.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
