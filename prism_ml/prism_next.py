# -*- coding: utf-8 -*-
"""
PRISM · что сделать дальше — готовый код под каждый шаг.

  На РЕАЛЬНОЙ выгрузке кейса (можно запустить уже сейчас):
    python3 prism_next.py cv [папка] [--target кредит]   GroupKFold на 5 фолдов вместо 3 случайных разбиений (~6 мин на цель)
    python3 prism_next.py importance [папка]             permutation importance: какие признаки реально двигают PR-AUC (~3 мин)
    python3 prism_next.py leak [папка]                   без переводов самому себе: не следствие ли это продукта (~6 мин)

  Нужны данные С ДАТАМИ — здесь только шаблон + прогон на игрушечной синтетике, чтобы код точно работал:
    python3 prism_next.py oot        out-of-time: учим на прошлом, проверяем на будущем (снимки признаков на дату T)
    python3 prism_next.py typeclf    шаг 3 пилота: классификатор типов A–E на ПОДТВЕРЖДЁННЫХ клиентом ответах
    python3 prism_next.py ab         A/B пилота: размер выборки, поправка на кластеры (группы), CUPED

  python3 prism_next.py selftest     oot + typeclf + ab (≈20 сек, без реальных данных)
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

_av = sys.argv[2:]
ARGS = [a for i, a in enumerate(_av) if not a.startswith('--') and (i == 0 or _av[i - 1] != '--target')]


# =====================================================================================
# 1. Кросс-валидация по группам (реальные данные)
# =====================================================================================
def run_cv(R, target='кредит', k=5):
    """Каждая группа ровно один раз в тесте. Даёт среднее И разброс, плюс парное сравнение по фолдам."""
    from sklearn.model_selection import GroupKFold
    from prism_common import load_all, fit_eval, metrics, CATS, TARGETS
    D = load_all(R); U, B, G, groups = D['U'], D['B'], D['G'], D['groups']
    y = U[TARGETS[target]].fillna(0).astype(int).values
    XB, XG = B.copy(), B.join(G)
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=k).split(XB, y, groups)):
        for variant, X in [('профиль', XB), ('профиль + граф', XG)]:
            s, _ = fit_eval(X, y, tr, te, [c in CATS for c in X.columns])
            rows.append(dict(fold=fold, variant=variant, **metrics(y[te], s)))
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows)
    piv = r.pivot(index='fold', columns='variant', values='pr_auc')
    diff = piv['профиль + граф'] - piv['профиль']
    t = stats.ttest_rel(piv['профиль + граф'], piv['профиль'])
    print(r.groupby('variant')[['pr_auc', 'roc_auc', 'lift10']].agg(['mean', 'std']).round(3).to_string())
    print(f'прирост PR-AUC по фолдам: {diff.round(3).tolist()} · среднее {diff.mean():.3f} · '
          f'граф лучше в {int((diff > 0).sum())} из {k} фолдов · парный t-тест p = {t.pvalue:.2g}')
    r.to_csv(f'results/cv_{target}.csv', index=False)
    return r


# =====================================================================================
# 2. Какие признаки важны (реальные данные)
# =====================================================================================
def run_importance(R, n_repeats=3):
    """Permutation importance на тесте: перемешиваем один признак — насколько падает PR-AUC.
    Честнее встроенной важности деревьев (та завышает признаки с большим числом значений).
    SHAP (как в Hunterilka) — следующий шаг, если перейти на CatBoost/LightGBM."""
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.inspection import permutation_importance
    from prism_common import load_all, fit_eval, CATS
    D = load_all(R); U, B, G, groups = D['U'], D['B'], D['G'], D['groups']
    y = U['CL_PRODUCT_LOA_MARK'].fillna(0).astype(int).values
    X = B.join(G)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0).split(X, groups=groups))
    _, m = fit_eval(X, y, tr, te, [c in CATS for c in X.columns])
    Xte, yte = X.iloc[te], y[te]
    if len(te) > 30000:                                  # подвыборка теста — ради скорости
        idx = np.random.default_rng(0).choice(len(te), 30000, replace=False); Xte, yte = Xte.iloc[idx], yte[idx]
    pi = permutation_importance(m, Xte, yte, scoring='average_precision', n_repeats=n_repeats, random_state=0, n_jobs=-1)
    imp = pd.DataFrame({'feature': X.columns, 'drop_pr_auc': pi.importances_mean, 'std': pi.importances_std})
    imp['block'] = np.where(imp.feature.isin(B.columns), 'профиль', 'граф')
    imp = imp.sort_values('drop_pr_auc', ascending=False)
    imp.to_csv('results/importance_credit.csv', index=False)
    print(imp.head(20).round(4).to_string(index=False))
    return imp


# =====================================================================================
# 2б. Обратная причинность: что если убрать переводы самому себе (реальные данные)
# =====================================================================================
def run_leak(R, seed=0):
    """self_amt — второй по важности признак. Подозрение: выдача кредита и размещение депозита —
    это перевод между СВОИМИ счетами, т. е. признак может быть следствием продукта, а не причиной.
    Проверяем: профиль / весь граф / граф без self_amt / граф без self_amt и без объёмов — кредит и депозит."""
    from sklearn.model_selection import GroupShuffleSplit
    from prism_common import load_all, fit_eval, metrics, CATS, TARGETS
    D = load_all(R); U, B, G, groups = D['U'], D['B'], D['G'], D['groups']
    vol = [c for c in G.columns if c.endswith(('_amt', '_cnt', '_deg')) or c == 'net_ratio']
    sets = {'профиль': [], 'весь граф': list(G.columns),
            'граф без self_amt': [c for c in G.columns if c != 'self_amt'],
            'граф без self_amt и объёмов': [c for c in G.columns if c != 'self_amt' and c not in vol]}
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed).split(B, groups=groups))
    rows = []
    for name in ['кредит', 'депозит']:
        y = U[TARGETS[name]].fillna(0).astype(int).values
        for k, cols in sets.items():
            X = B.join(G[cols]) if cols else B
            s, _ = fit_eval(X, y, tr, te, [c in CATS for c in X.columns])
            rows.append(dict(target=name, variant=k, pr_auc=round(metrics(y[te], s)['pr_auc'], 4)))
            print(rows[-1], flush=True)
    r = pd.DataFrame(rows); r.to_csv('results/leak_check.csv', index=False)
    print(r.pivot(index='variant', columns='target', values='pr_auc').to_string())
    return r


# =====================================================================================
# 3. Out-of-time (нужны даты) — шаблон
# =====================================================================================
def snapshot(tx, opened, T, lookback=180, horizon=60):
    """Снимок на дату T: признаки — только из платежей [T−lookback, T), цель — продукт открыт в (T, T+horizon].
    Ровно так убирается главная слабость H1: без дат признак мог быть СЛЕДСТВИЕМ уже открытого продукта."""
    w = tx[(tx.date >= T - pd.Timedelta(days=lookback)) & (tx.date < T)]
    e = w.groupby(['src', 'dst']).agg(amt=('amt', 'sum'), cnt=('amt', 'size')).reset_index()
    out = e.groupby('src').amt.agg(out_amt='sum'); inn = e.groupby('dst').amt.agg(in_amt='sum')
    sh = e.amt / e.groupby('dst').amt.transform('sum')
    top1 = sh.groupby(e.dst).max().rename('in_top1')
    deg = e.groupby('dst').src.nunique().rename('in_deg')
    F = pd.concat([np.log1p(out), np.log1p(inn), top1, deg], axis=1)
    F['T'] = T
    had = set(opened[opened.date <= T].company)                          # у кого продукт УЖЕ есть — не цель
    new = set(opened[(opened.date > T) & (opened.date <= T + pd.Timedelta(days=horizon))].company)
    F = F[~F.index.isin(had)]
    F['y'] = F.index.isin(new).astype(int)
    return F


def run_oot(seed=0):
    """Игрушка: 600 компаний, 15 месяцев платежей; продукт открывают чаще те, у кого высокая концентрация.
    Обучение на снимках до cutoff, тест — на снимках после (с зазором horizon, чтобы цели не пересекались)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)
    n, days = 600, pd.date_range('2025-01-01', '2026-03-31')
    conc = rng.beta(2, 2, n)                                            # «зависимость от одного покупателя»
    rows = []
    for c in range(n):
        k = rng.integers(2, 8); p = np.r_[conc[c], (1 - conc[c]) * rng.dirichlet(np.ones(k - 1))]
        for d in rng.choice(days, 60):
            rows.append((d, f'B{c % 50}_{rng.choice(k, p=p)}', f'U{c}', rng.lognormal(13, 1)))
    tx = pd.DataFrame(rows, columns=['date', 'src', 'dst', 'amt'])
    p_open = 0.002 + 0.01 * conc                                        # в день наблюдения шанс открыть продукт
    opened = pd.DataFrame([(f'U{c}', rng.choice(days)) for c in range(n) if rng.random() < p_open[c] * 60],
                          columns=['company', 'date'])
    snaps = pd.concat([snapshot(tx, opened, T) for T in pd.date_range('2025-07-01', '2026-01-01', freq='MS')])
    cutoff, horizon = pd.Timestamp('2025-11-01'), pd.Timedelta(days=60)
    tr = snaps[snaps['T'] + horizon <= cutoff]; te = snaps[snaps['T'] >= cutoff]
    feats = ['out_amt', 'in_amt', 'in_top1', 'in_deg']
    m = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(tr[feats], tr.y)
    ap = average_precision_score(te.y, m.predict_proba(te[feats])[:, 1])
    print(f'OOT-шаблон: снимков обучения {len(tr)} (до {cutoff.date()} − 60 дн), теста {len(te)} (с {cutoff.date()}), '
          f'доля «да» в тесте {te.y.mean():.3f}, PR-AUC {ap:.3f}  ← игрушечные данные, цифра ничего не доказывает')
    return ap


# =====================================================================================
# 4. Классификатор типов A–E на подтверждённых ответах (шаг 3 пилота)
# =====================================================================================
def run_typeclf(label_noise=0.1, seed=0):
    """Шаг 1 — правила (prism_types.py) дают тип; шаг 2 — клиент в Альфа-Боссе жмёт «всё верно / поправить»;
    шаг 3 — учим многоклассовый бустинг на признаках эпизодов и ПОДТВЕРЖДЁННЫХ метках.
    Здесь «подтверждения» имитируются: заложенный тип + 10% исправлений случайным типом."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import f1_score, confusion_matrix
    import prism_types as PT
    tx, bal, truth = PT.make_synthetic(jitter=2, amt_noise=0.15, seed=seed)    # шумная версия — правила там ошибаются
    _, eps = PT.classify(tx, bal)
    rng = np.random.default_rng(seed)
    lab = truth.reindex(eps.company).values.copy()
    flip = rng.random(len(lab)) < label_noise
    lab[flip] = rng.choice(list('ABCDE'), flip.sum())
    feats = ['top1', 'n_sync', 'n_late', 'n_split', 'tax_late', 'dipped', 'min_bal_days', 'e_flag']
    X = eps[feats].astype(float)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    pred = cross_val_predict(clf, X, lab, groups=eps.company, cv=GroupKFold(5))   # компания целиком в одном фолде
    true = truth.reindex(eps.company).values
    rules = eps.type.replace({'C?': 'C', '?': 'нет'}).values              # эпизодный тип по правилам
    print(f'эпизодов {len(eps)} · macro-F1 к заложенному типу: правила {f1_score(true, rules, average="macro"):.2f}, '
          f'классификатор {f1_score(true, pred, average="macro"):.2f}  ← синтетика, круговая проверка кода')
    print(pd.DataFrame(confusion_matrix(true, pred, labels=list('ABCDE')), index=list('ABCDE'), columns=list('ABCDE')))
    return pred


# =====================================================================================
# 5. A/B пилота: размер выборки, кластеры, CUPED
# =====================================================================================
def n_per_arm(p0, p1, alpha=0.05, power=0.8):
    """Двухвыборочный тест долей: сколько наблюдений на ветку."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil((za + zb) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p1 - p0) ** 2))


def design_effect(m, icc):
    """Рандомизируем ГРУППЫ (лимиты и адресат общие) → наблюдения внутри группы похожи → нужно больше."""
    return 1 + (m - 1) * icc


def cuped(y, x):
    """CUPED: y − θ(x − x̄), θ = cov(x, y)/var(x); x — та же метрика ДО теста. Среднее не меняется, дисперсия падает."""
    theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean())


def run_ab(seed=0):
    print('Размер выборки (α = 0,05, мощность 80%) — те же цифры, что в материалах защиты:')
    for p0, p1, what in [(0.02, 0.03, 'CTR 2% → 3%'), (0.01, 0.012, 'заявки 1% → 1,2%')]:
        n = n_per_arm(p0, p1)
        nc = int(n * design_effect(1.5, 0.05)); sp = lambda v: f'{v:,}'.replace(',', ' ')
        print(f'  {what}: {sp(n)} на ветку; с поправкой на группы (1,5 компании в группе, ICC 0,05): {sp(nc)}')
    rng = np.random.default_rng(seed)                                   # игрушка для CUPED
    n = 4458; x = rng.poisson(2, n).astype(float)                        # заявки за 6 мес. до теста
    arm = rng.random(n) < 0.5
    y = 0.6 * x + rng.normal(0, 1, n) + 0.15 * arm                     # заложенный эффект +0,15
    for name, v in [('обычная разница средних', y), ('CUPED', cuped(y, x))]:
        d = v[arm].mean() - v[~arm].mean()
        se = np.sqrt(v[arm].var(ddof=1) / arm.sum() + v[~arm].var(ddof=1) / (~arm).sum())
        print(f'  {name}: эффект {d:.3f} ± {1.96 * se:.3f} (95% ДИ), p = {2 * stats.norm.sf(abs(d / se)):.3g}')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    R = ARGS[0] if ARGS else 'data_raw'
    if cmd == 'cv':
        tgt = sys.argv[sys.argv.index('--target') + 1] if '--target' in sys.argv else 'кредит'
        run_cv(R, tgt)
    elif cmd == 'importance': run_importance(R)
    elif cmd == 'leak': run_leak(R)
    elif cmd == 'oot': run_oot()
    elif cmd == 'typeclf': run_typeclf()
    elif cmd == 'ab': run_ab()
    elif cmd == 'selftest':
        run_oot(); print(); run_typeclf(); print(); run_ab()
    else: print(__doc__)
