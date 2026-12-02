# -*- coding: utf-8 -*-
"""
PRISM · общий модуль: загрузка выгрузки кейса и сборка признаков.

Логика 1-в-1 как в prism_model.py (тот скрипт оставлен самодостаточным, чтобы
результаты results.csv воспроизводились ровно им). Этот модуль нужен
дополнительным скриптам: check_clients_only.py и prism_facts_extra.py.

    from prism_common import load_all
    D = load_all('data_raw')        # словарь со всеми таблицами и признаками
"""
import numpy as np
import pandas as pd

CATS = ['ORG_TYPE', 'OKFS_NAME', 'ECO_MARK_LABEL', 'REGION', 'CL_TYPE', 'okved2']
TARGETS = {'кредит': 'CL_PRODUCT_LOA_MARK', 'депозит': 'CL_PRODUCT_DEP_MARK', 'гарантии': 'CL_PRODUCT_GAR_MARK'}


def load_companies(R):
    u = pd.read_csv(R + 'Uid_data.csv', sep=';', encoding='cp1251', low_memory=False)
    n_rows = len(u)
    # один SYNTHETIC_U повторяется 241 142 раза (артефакт обезличивания) — одна строка на компанию,
    # при дублях предпочитаем действующего клиента и максимальную выручку
    u['_cl'] = (u.CL_TYPE == 'CLIENT').astype(int)
    u = u.sort_values(['_cl', 'REVENUE_COMPANY'], ascending=False).drop_duplicates('SYNTHETIC_U').drop(columns='_cl')
    return u.set_index('SYNTHETIC_U'), n_rows


def load_payments(R):
    p = pd.read_csv(R + 'Uid_payment.csv', sep=';', encoding='cp1251', decimal=',')
    p = p.rename(columns={'PAYER': 'src', 'BENEFICIARY': 'dst', 'PAY_AMT': 'amt', 'PAY_CNT': 'cnt'})
    self_pay = p[p.src == p.dst].groupby('src').amt.sum().rename('self_amt')
    return p[p.src != p.dst].copy(), self_pay, p


def profile_features(u):
    """13 признаков профиля — то, что оптимизатор знает из анкеты."""
    B = pd.DataFrame(index=u.index)
    B['revenue'] = np.log1p(u.REVENUE_COMPANY.clip(lower=0))
    B['revenue_group'] = np.log1p(u.REVENUE_GROUP.clip(lower=0))
    B['workers'] = np.log1p(u.AMOUNT_WORKERS_FNS.fillna(u.AMOUNT_WORKERS_SPARK).fillna(0))
    B['age_days'] = (pd.Timestamp('2026-01-01') - pd.to_datetime(u.OGRN_DATE, errors='coerce')).dt.days
    B['fts'] = (u.FTS_FLAG.fillna(0) > 0).astype(int)
    B['negative'] = u.NEGATIVEMARK.fillna(0)          # по словарю кейса: «наличие ключевого собственника»
    for c in ['ORG_TYPE', 'OKFS_NAME', 'ECO_MARK_LABEL', 'REGION', 'CL_TYPE']:
        B[c] = u[c].astype('category').cat.codes
    B['okved2'] = u.MAINOKVED_CODE.astype(str).str[:2].astype('category').cat.codes
    B['in_group'] = (u.GROUP_ID != 'group_NAN').astype(int)
    for c in CATS:   # HistGB принимает до 255 категорий: топ-240 оставляем, редкие → −1 (как пропуск)
        vc = B[c].value_counts(); keep = set(vc.index[:240]); B[c] = B[c].where(B[c].isin(keep), -1)
    return B


def graph_features(u, p, self_pay, f):
    """42 признака из графа платежей."""
    grp = u.GROUP_ID.where(u.GROUP_ID != 'group_NAN')
    ok2 = u.MAINOKVED_CODE.astype(str).str[:2]
    p = p.copy()
    p['g_src'] = grp.reindex(p.src).values
    p['g_dst'] = grp.reindex(p.dst).values
    p['intra'] = (p.g_src == p.g_dst) & p.g_src.notna()
    p['ok_src'] = ok2.reindex(p.src).values
    p['ok_dst'] = ok2.reindex(p.dst).values

    G = pd.DataFrame(index=u.index)

    def side(df, key, other, pref):
        tot = df.groupby(key).amt.sum()
        G[pref + '_amt'] = np.log1p(tot)
        G[pref + '_cnt'] = np.log1p(df.groupby(key).cnt.sum())
        G[pref + '_deg'] = df.groupby(key)[other].nunique()
        sh = df.amt / df.groupby(key).amt.transform('sum')
        G[pref + '_hhi'] = (sh ** 2).groupby(df[key]).sum()
        G[pref + '_top1'] = sh.groupby(df[key]).max()
        G[pref + '_intra_sh'] = df.amt.where(df.intra, 0).groupby(df[key]).sum() / tot

    side(p, 'src', 'dst', 'out')
    side(p, 'dst', 'src', 'in')

    top_ok = p.groupby('ok_dst').amt.sum().sort_values(ascending=False).index[:12]
    sh_out = p.pivot_table(index='src', columns='ok_dst', values='amt', aggfunc='sum').reindex(columns=top_ok).fillna(0)
    sh_out = sh_out.div(sh_out.sum(axis=1).replace(0, np.nan), axis=0)
    for c in sh_out.columns: G['pay_sec_' + str(c)] = sh_out[c]
    sh_in = p.pivot_table(index='dst', columns='ok_src', values='amt', aggfunc='sum').reindex(columns=top_ok).fillna(0)
    sh_in = sh_in.div(sh_in.sum(axis=1).replace(0, np.nan), axis=0)
    for c in sh_in.columns: G['recv_sec_' + str(c)] = sh_in[c]

    G['net_ratio'] = (G.in_amt - G.out_amt)
    G['self_amt'] = np.log1p(self_pay.reindex(u.index).fillna(0))

    intra_in = p[p.intra].groupby('dst').amt.sum()
    tmp = pd.DataFrame({'amt': intra_in, 'g': grp.reindex(intra_in.index)}).dropna()
    tc = tmp.sort_values('amt', ascending=False).drop_duplicates('g').index
    G['is_treasury'] = u.index.isin(tc).astype(int)
    G['group_size'] = grp.map(grp.value_counts()).fillna(1)

    f = f.copy()
    per_f = f.groupby('SYNTHETIC_F').SYNTHETIC_U.nunique()
    f['f_deg'] = f.SYNTHETIC_F.map(per_f)
    G['person_max_deg'] = f.groupby('SYNTHETIC_U').f_deg.max().reindex(u.index)
    G['n_persons'] = f.groupby('SYNTHETIC_U').SYNTHETIC_F.nunique().reindex(u.index)
    return G.astype(float), p, grp, list(top_ok)


def fit_eval(X, y, tr, te, cat_mask):
    """Та же модель и те же параметры, что в prism_model.py."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
                                       categorical_features=cat_mask, random_state=0,
                                       early_stopping=True, validation_fraction=0.1)
    m.fit(X.iloc[tr], y[tr])
    return m.predict_proba(X.iloc[te])[:, 1], m


def metrics(y, s, mask=None):
    """PR-AUC, ROC-AUC, lift@10%, попаданий на 1000 в топ-10% — как в prism_model.py."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    if mask is not None: y, s = y[mask], s[mask]
    k = max(1, int(len(y) * 0.1)); top = np.argsort(-s)[:k]
    return dict(pr_auc=average_precision_score(y, s), roc_auc=roc_auc_score(y, s),
                lift10=float(y[top].mean() / y.mean()), hits_per_1000=float(1000 * y[top].mean()))


def load_all(R='data_raw'):
    R = R.rstrip('/') + '/'
    u, n_rows = load_companies(R)
    p, self_pay, p_all = load_payments(R)
    f = pd.read_csv(R + 'Fid_Uid_link.csv', sep=';', encoding='cp1251')
    B = profile_features(u)
    G, p, grp, top_ok = graph_features(u, p, self_pay, f)
    has_pay = G.in_amt.notna() | G.out_amt.notna()
    U = u[has_pay]
    groups = grp.reindex(U.index).fillna(pd.Series(U.index, index=U.index))
    seg = ((U.REVENUE_COMPANY >= 5e8) & (U.REVENUE_COMPANY <= 1e10)).values
    return dict(u=u, n_rows=n_rows, p=p, p_all=p_all, self_pay=self_pay, f=f, B=B[has_pay], G=G[has_pay],
                U=U, groups=groups, seg=seg, grp=grp, top_ok=top_ok)
