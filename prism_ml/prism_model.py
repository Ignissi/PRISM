# -*- coding: utf-8 -*-
"""
PRISM · проверка гипотезы H1 на обезличенной выгрузке банка.

Вопрос: делают ли признаки из графа платежей (кому платит компания, кто платит ей,
структура группы) модель look-alike точнее, чем только профиль компании?

Как проверяем:
  1. Собираем признаки профиля (как у оптимизатора сейчас) и признаки графа.
  2. Обучаем ОДНУ И ТУ ЖЕ модель (градиентный бустинг) на двух наборах признаков.
  3. Цель — флаг наличия продукта (так учится look-alike банка).
  4. Тест — на группах компаний, которых модель не видела (GroupShuffleSplit по GROUP_ID),
     чтобы модель не «запоминала» холдинг.
  5. Метрика — PR-AUC (классы редкие), плюс lift@10% и попадания на 1000 показов.

Запуск:  python3 prism_model.py [папка_с_Uid_csv]            (полный прогон, ~18 минут)
         python3 prism_model.py [папка_с_Uid_csv] --quick    (одно разбиение, ~4 минуты)
Результаты пишутся в текущую папку: results.csv, results_raw.csv, ablation.csv.
"""
import sys, time, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score

T0 = time.time()
QUICK = '--quick' in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith('--')]
R = (ARGS[0] if ARGS else 'data_raw').rstrip('/') + '/'
def log(*a): print(f'[{time.time()-T0:6.0f}s]', *a, flush=True)

# ----------------------------------------------------------------------------
# 1. Данные
# ----------------------------------------------------------------------------
log('читаем компании')
u = pd.read_csv(R + 'Uid_data.csv', sep=';', encoding='cp1251', low_memory=False)
# один SYNTHETIC_U встречается 241 142 раза с разными профилями (артефакт обезличивания) —
# оставляем компании с уникальным id; дубликаты схлопываем, предпочитая CLIENT и максимальную выручку
u['_cl'] = (u.CL_TYPE == 'CLIENT').astype(int)
u = u.sort_values(['_cl', 'REVENUE_COMPANY'], ascending=False).drop_duplicates('SYNTHETIC_U').drop(columns='_cl')
u = u.set_index('SYNTHETIC_U')
log('компаний', len(u))

log('читаем платежи')
p = pd.read_csv(R + 'Uid_payment.csv', sep=';', encoding='cp1251', decimal=',')
p = p.rename(columns={'PAYER': 'src', 'BENEFICIARY': 'dst', 'PAY_AMT': 'amt', 'PAY_CNT': 'cnt'})
self_pay = p[p.src == p.dst].groupby('src').amt.sum().rename('self_amt')   # переводы самому себе — отдельно
p = p[p.src != p.dst]                                                       # из графа исключаем
log('рёбер платежей', len(p))

f = pd.read_csv(R + 'Fid_Uid_link.csv', sep=';', encoding='cp1251')

# ----------------------------------------------------------------------------
# 2. Признаки профиля — то, что у оптимизатора есть сейчас
# ----------------------------------------------------------------------------
B = pd.DataFrame(index=u.index)
B['revenue'] = np.log1p(u.REVENUE_COMPANY.clip(lower=0))
B['revenue_group'] = np.log1p(u.REVENUE_GROUP.clip(lower=0))
B['workers'] = np.log1p(u.AMOUNT_WORKERS_FNS.fillna(u.AMOUNT_WORKERS_SPARK).fillna(0))
B['age_days'] = (pd.Timestamp('2026-01-01') - pd.to_datetime(u.OGRN_DATE, errors='coerce')).dt.days
B['fts'] = (u.FTS_FLAG.fillna(0) > 0).astype(int)
B['negative'] = u.NEGATIVEMARK.fillna(0)
for c in ['ORG_TYPE', 'OKFS_NAME', 'ECO_MARK_LABEL', 'REGION', 'CL_TYPE']:
    B[c] = u[c].astype('category').cat.codes
B['okved2'] = u.MAINOKVED_CODE.astype(str).str[:2].astype('category').cat.codes
B['in_group'] = (u.GROUP_ID != 'group_NAN').astype(int)
cats = ['ORG_TYPE', 'OKFS_NAME', 'ECO_MARK_LABEL', 'REGION', 'CL_TYPE', 'okved2']
for c in cats:   # HistGB принимает до 255 категорий — редкие схлопываем
    vc = B[c].value_counts(); keep = set(vc.index[:240]); B[c] = B[c].where(B[c].isin(keep), -1)

# ----------------------------------------------------------------------------
# 3. Признаки графа платежей — то, что мы добавляем
# ----------------------------------------------------------------------------
log('считаем признаки графа')
grp = u.GROUP_ID.where(u.GROUP_ID != 'group_NAN')
ok2 = u.MAINOKVED_CODE.astype(str).str[:2]
p['g_src'] = grp.reindex(p.src).values
p['g_dst'] = grp.reindex(p.dst).values
p['intra'] = (p.g_src == p.g_dst) & p.g_src.notna()        # перевод внутри своей группы
p['ok_src'] = ok2.reindex(p.src).values
p['ok_dst'] = ok2.reindex(p.dst).values

G = pd.DataFrame(index=u.index)
def side(df, key, other, pref):
    """Признаки по одной стороне графа: key — чья сторона, other — контрагент."""
    tot = df.groupby(key).amt.sum()
    G[pref + '_amt'] = np.log1p(tot)
    G[pref + '_cnt'] = np.log1p(df.groupby(key).cnt.sum())
    G[pref + '_deg'] = df.groupby(key)[other].nunique()
    sh = df.amt / df.groupby(key).amt.transform('sum')          # доля каждого контрагента
    G[pref + '_hhi'] = (sh ** 2).groupby(df[key]).sum()         # концентрация (Херфиндаль)
    G[pref + '_top1'] = sh.groupby(df[key]).max()               # доля крупнейшего
    G[pref + '_intra_sh'] = df.amt.where(df.intra, 0).groupby(df[key]).sum() / tot   # доля своей группы
side(p, 'src', 'dst', 'out')     # кому платит
side(p, 'dst', 'src', 'in')      # кто платит ему

# «фактическая отрасль»: доли выплат по отраслям получателей (топ-12 ОКВЭД-2 по сумме)
top_ok = p.groupby('ok_dst').amt.sum().sort_values(ascending=False).index[:12]
sh_out = p.pivot_table(index='src', columns='ok_dst', values='amt', aggfunc='sum').reindex(columns=top_ok).fillna(0)
sh_out = sh_out.div(sh_out.sum(axis=1).replace(0, np.nan), axis=0)
for c in sh_out.columns: G['pay_sec_' + str(c)] = sh_out[c]
sh_in = p.pivot_table(index='dst', columns='ok_src', values='amt', aggfunc='sum').reindex(columns=top_ok).fillna(0)
sh_in = sh_in.div(sh_in.sum(axis=1).replace(0, np.nan), axis=0)
for c in sh_in.columns: G['recv_sec_' + str(c)] = sh_in[c]

G['net_ratio'] = (G.in_amt - G.out_amt)                       # получает больше, чем платит?
G['self_amt'] = np.log1p(self_pay.reindex(u.index).fillna(0))

# структура группы: казначейский центр — получает больше всех от своей группы
intra_in = p[p.intra].groupby('dst').amt.sum()
tmp = pd.DataFrame({'amt': intra_in, 'g': grp.reindex(intra_in.index)}).dropna()
tc = tmp.sort_values('amt', ascending=False).drop_duplicates('g').index
G['is_treasury'] = u.index.isin(tc).astype(int)
G['group_size'] = grp.map(grp.value_counts()).fillna(1)

# физлица: сколько компаний на одном человеке
per_f = f.groupby('SYNTHETIC_F').SYNTHETIC_U.nunique()
f['f_deg'] = f.SYNTHETIC_F.map(per_f)
G['person_max_deg'] = f.groupby('SYNTHETIC_U').f_deg.max().reindex(u.index)
G['n_persons'] = f.groupby('SYNTHETIC_U').SYNTHETIC_F.nunique().reindex(u.index)
G = G.astype(float)
log('признаков графа', G.shape[1])

# ----------------------------------------------------------------------------
# 4. Вселенная и цели
# ----------------------------------------------------------------------------
has_pay = G.in_amt.notna() | G.out_amt.notna()
U = u[has_pay]; B = B[has_pay]; G = G[has_pay]
groups = grp.reindex(U.index).fillna(pd.Series(U.index, index=U.index))   # без группы — сама себе группа
seg = ((U.REVENUE_COMPANY >= 5e8) & (U.REVENUE_COMPANY <= 1e10)).values  # средний бизнес 0,5–10 млрд
log('компаний с платежами', len(U), '· в сегменте', int(seg.sum()))

TARGETS = {'кредит': 'CL_PRODUCT_LOA_MARK', 'депозит': 'CL_PRODUCT_DEP_MARK', 'гарантии': 'CL_PRODUCT_GAR_MARK'}
SEEDS = [0] if QUICK else [0, 1, 2]

def fit_eval(X, y, tr, te, cat_mask):
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
                                       categorical_features=cat_mask, random_state=0,
                                       early_stopping=True, validation_fraction=0.1)
    m.fit(X.iloc[tr], y[tr])
    return m.predict_proba(X.iloc[te])[:, 1]

def metrics(y, s, mask=None):
    if mask is not None: y, s = y[mask], s[mask]
    k = max(1, int(len(y) * 0.1)); top = np.argsort(-s)[:k]
    return dict(pr_auc=average_precision_score(y, s), roc_auc=roc_auc_score(y, s),
                lift10=float(y[top].mean() / y.mean()), hits_per_1000=float(1000 * y[top].mean()))

# ----------------------------------------------------------------------------
# 5. Эксперимент: профиль vs профиль + граф
# ----------------------------------------------------------------------------
rows = []
XB = B.copy(); XG = B.join(G)
for name, col in TARGETS.items():
    y = U[col].fillna(0).astype(int).values
    for seed in SEEDS:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(XB, groups=groups))
        for variant, X in [('профиль', XB), ('профиль + граф', XG)]:
            cat_mask = [c in cats for c in X.columns]
            s = fit_eval(X, y, tr, te, cat_mask)
            r = dict(target=name, seed=seed, variant=variant, **metrics(y[te], s))
            r.update({'seg_' + k: v for k, v in metrics(y[te], s, seg[te]).items()})
            rows.append(r); log(name, seed, variant, f"PR-AUC {r['pr_auc']:.3f} · сегмент {r['seg_pr_auc']:.3f} · lift {r['lift10']:.1f} · на 1000: {r['hits_per_1000']:.0f}")

res = pd.DataFrame(rows)
summary = res.groupby(['target', 'variant'])[['pr_auc', 'roc_auc', 'lift10', 'hits_per_1000', 'seg_pr_auc', 'seg_hits_per_1000']].mean().round(3)
print('\n=== ИТОГ (среднее по разбиениям) ===\n', summary.to_string())
summary.to_csv('results.csv')
res.to_csv('results_raw.csv', index=False)

# ----------------------------------------------------------------------------
# 6. Абляция: какой блок признаков даёт прирост (кредит, одно разбиение)
# ----------------------------------------------------------------------------
log('абляция')
y = U['CL_PRODUCT_LOA_MARK'].fillna(0).astype(int).values
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0).split(XB, groups=groups))
whom = [c for c in G.columns if c.startswith(('pay_sec_', 'recv_sec_')) or c.endswith(('_hhi', '_top1'))]
vol = [c for c in G.columns if c.endswith(('_amt', '_cnt', '_deg')) or c == 'net_ratio']
struct = ['in_intra_sh', 'out_intra_sh', 'is_treasury', 'group_size', 'person_max_deg', 'n_persons']
abl = {'профиль': [], 'весь граф': list(G.columns), 'граф без объёмов и своих переводов': [c for c in G.columns if c not in vol + ['self_amt']],
       'только «кому платишь»': whom, 'только объёмы': vol, 'только структура': struct}
abl_rows = []
for k, cols in abl.items():
    X = XB.join(G[cols]) if cols else XB
    s = fit_eval(X, y, tr, te, [c in cats for c in X.columns])
    abl_rows.append(dict(variant=k, pr_auc=round(average_precision_score(y[te], s), 4)))
    log('абляция', k, abl_rows[-1]['pr_auc'])
abl_df = pd.DataFrame(abl_rows); abl_df.to_csv('ablation.csv', index=False)
base, full, whom_only = abl_df.set_index('variant').pr_auc[['профиль', 'весь граф', 'только «кому платишь»']]
print('\n=== АБЛЯЦИЯ (кредит) ===\n', abl_df.to_string(index=False))
print(f"\nотношение приростов «кому платишь» / весь граф: {(whom_only-base)/(full-base):.0%} (блоки пересекаются — не причинная доля)")
log('готово')
