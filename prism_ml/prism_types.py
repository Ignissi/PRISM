# -*- coding: utf-8 -*-
"""
PRISM · типы финдиректора A–E — ПРАВИЛА на платежах С ДАТАМИ (шаг 1 пилота).

ВАЖНО, честно:
  * В выгрузке кейса дат нет, поэтому на реальных данных этот код НЕ запускался.
  * Самотест ниже гоняет правила на синтетике, которую сам же и генерирует.
    Это проверка, что КОД правильно находит заложенное поведение (нет багов в окнах,
    задержках, дроблении). Это НЕ проверка гипотезы «пять типов существуют и полезны» —
    синтетика по построению содержит ровно эти пять типов (круговая проверка).
  * Гипотезу проверяет только пилот: правила → подтверждение клиентом в Альфа-Боссе →
    классификатор на подтверждённых ответах (см. prism_next.py typeclf).

Вход (так выглядела бы выгрузка РКО с датами):
  tx  : date, src, dst, amt, kind      kind ∈ {'buyer','supplier','salary','tax','other'}
        'buyer' — поступление от покупателя; остальные — назначение исходящего платежа
  bal : date, company, balance         остаток на конец дня
Даты — рабочие дни (pandas Timestamp). Все пороги — в рабочих днях.

Запуск:  python3 prism_types.py              самотест на синтетике (≈5 сек)
         python3 prism_types.py --noisy      самотест с сильным шумом — где правила ломаются
"""
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- пороги (стартовые, калибруются в тени)
DELAY_BD = 5          # задержка = платёж позже своего ритма больше чем на 5 рабочих дней
TOP1_A = 0.5          # A: доля одного плательщика ≥ 50%
LATE_MIN_A = 2        # A: ≥ 2 регулярных получателя оплачены позже на ≥ 5 дней
PAYOUT_DAYS_B = 5     # B: остаток в эпизоде ниже выплат за 5 дней
SPLIT_EPIS_C = 2      # C: дробление в ≥ 2 эпизодах
SYSTEMIC_D = 5        # D: тот же плательщик задерживает ≥ 5 клиентам одновременно
SYNC_D = 3            # «одновременно» = начала эпизодов в пределах 3 рабочих дней
E_RUN = 14            # E: остаток выше выплат на 30 дней вперёд ≥ 14 дней подряд
E_HORIZON = 30
STABLE = 0.7          # тип устойчив, если повторяется в ≥ 70% эпизодов
ASK = 0.5             # уверенность < 0,5 → вопрос вместо оффера

ACTION = {'A': ('факторинг под этого покупателя', 'деньги пришли ≤ 3 дней назад, до пика выплат ≥ 5 дней'),
          'B': ('кредитная линия', '7 дней после поступления денег'),
          'C': ('овердрафт', '7 дней до прогнозного разрыва'),
          'D': ('запас до поступления (без рекламы)', '2-й рабочий день задержки'),
          'E': ('вклад до следующего поступления', 'после пика выплат')}


# ================================================================ правила
def _bd(dates, base):
    """Даты → номер рабочего дня от base."""
    return np.busday_count(np.datetime64(pd.Timestamp(base).date()), pd.to_datetime(pd.Series(dates)).values.astype('datetime64[D]'))


def find_episodes(tx, base):
    """Эпизод задержки: крупнейший плательщик компании заплатил позже своего ритма (медианы интервалов) > DELAY_BD."""
    inc = tx[tx.kind == 'buyer']
    share = inc.groupby(['dst', 'src']).amt.sum()
    share = share / share.groupby(level=0).transform('sum')
    rows = []
    for c, s in share.groupby(level=0):
        payer = s.droplevel(0).idxmax(); top1 = float(s.max())
        d = np.sort(_bd(inc[(inc.dst == c) & (inc.src == payer)].date, base))
        if len(d) < 3: continue
        gaps = np.diff(d); rhythm = float(np.median(gaps))
        for prev, arr, g in zip(d[:-1], d[1:], gaps):
            if g > rhythm + DELAY_BD:
                rows.append(dict(company=c, payer=payer, top1=top1, start=int(prev + rhythm), end=int(arr)))
    return pd.DataFrame(rows)


def mark_systemic(ep):
    """D: один и тот же плательщик задерживает ≥ SYSTEMIC_D компаниям, эпизоды начались почти одновременно."""
    ep = ep.copy(); ep['n_sync'] = 0
    for payer, g in ep.groupby('payer'):
        for i, r in g.iterrows():
            ep.at[i, 'n_sync'] = g.loc[(g.start - r.start).abs() <= SYNC_D, 'company'].nunique()
    ep['systemic'] = ep.n_sync >= SYSTEMIC_D
    return ep


def calm_rhythm(d, amts, windows):
    """Обычный ритм и обычная сумма получателя — только по спокойным периодам (вне эпизодов задержки),
    иначе сами задержки и дробления испортят «норму»."""
    inside = np.zeros(len(d), bool)
    for s0, e0 in windows: inside |= (d >= s0 - 2) & (d <= e0 + 3)
    gaps = [d[i + 1] - d[i] for i in range(len(d) - 1)
            if not inside[i] and not inside[i + 1] and not any(d[i] < s0 <= d[i + 1] for s0, _ in windows)]
    rhythm = float(np.median(gaps)) if gaps else float(np.median(np.diff(d)))
    typical = float(np.median(amts[~inside])) if (~inside).any() else float(np.median(amts))
    return rhythm, typical


def describe_episode(c, e, out_c, windows, bal_c, daily_out):
    """Что компания сделала с исходящими платежами в окне эпизода e."""
    n_late = n_split = 0; tax_late = False
    for (r, kind), g in out_c.groupby(['dst', 'kind']):
        g = g.sort_values('d'); d = g.d.values
        if len(d) < 4: continue                                         # нерегулярный получатель — не смотрим
        rhythm, typical = calm_rhythm(d, g.amt.values, windows)
        before = d[d < e.start]
        if not len(before): continue
        expected = before[-1] + rhythm
        if not (e.start - 2 <= expected <= e.end): continue            # платёж этому получателю пришёлся на эпизод
        tol = rhythm / 2                                                 # «этот» платёж — ближайший к ожидаемой дате
        win = g[(g.d >= expected - tol) & (g.d <= e.end + 3)]
        if len(win) >= 2 and 0.7 <= win.amt.sum() / typical <= 1.3 and win.amt.max() <= 0.8 * typical:
            n_split += kind == 'supplier'                                # раздробил платёж на части
            continue
        after = d[d >= expected - tol]
        lag = (after[0] - expected) if len(after) else 99
        if kind == 'supplier' and lag >= DELAY_BD: n_late += 1          # сдвинул поставщика
        if kind in ('salary', 'tax') and lag >= 2: tax_late = True       # задержал зарплату/налоги
    b = bal_c[(bal_c.d >= e.start) & (bal_c.d <= e.end)].balance
    min_bal = float(b.min()) if len(b) else np.nan
    return dict(n_late=n_late, n_split=n_split, tax_late=tax_late,
                dipped=bool(min_bal < PAYOUT_DAYS_B * daily_out),
                min_bal_days=round(min_bal / daily_out, 2) if daily_out else np.nan)   # запас в днях выплат


def e_flag(bal_c, out_by_day):
    """E: остаток выше выплат на 30 рабочих дней вперёд ≥ 14 дней подряд."""
    fwd = out_by_day[::-1].rolling(E_HORIZON, min_periods=1).sum()[::-1]
    ok = (bal_c.set_index('d').balance.reindex(fwd.index) > fwd).astype(int).values
    run = best = 0
    for v in ok:
        run = run + 1 if v else 0; best = max(best, run)
    return best >= E_RUN


def classify(tx, bal):
    """Тип A–E на компанию + уверенность + продукт и момент. Возвращает (по_компаниям, по_эпизодам)."""
    tx = tx.copy(); tx['date'] = pd.to_datetime(tx.date)
    base = tx.date.min()
    bal = bal.assign(d=_bd(bal.date, base))
    days = np.arange(0, int(_bd(pd.Series([tx.date.max()]), base)[0]) + 1)
    ep = mark_systemic(find_episodes(tx, base))
    out_all = tx[tx.kind != 'buyer'].assign(d=lambda x: _bd(x.date, base))
    res, ep_rows = [], []
    for c in sorted(set(tx.dst[tx.kind == 'buyer'])):
        bal_c = bal[bal.company == c]
        obd = out_all[out_all.src == c].groupby('d').amt.sum().reindex(days, fill_value=0)
        daily_out = float(obd.mean())
        eflag = e_flag(bal_c, obd)
        labels = []
        ep_c = ep[ep.company == c]
        windows = list(zip(ep_c.start, ep_c.end))
        out_c = out_all[out_all.src == c]
        for _, e in ep_c.iterrows():
            x = describe_episode(c, e, out_c, windows, bal_c, daily_out)
            if e.systemic: t = 'D'
            elif x['n_split'] >= 1: t = 'C?'                     # станет C, если дробил в ≥ 2 эпизодах
            elif e.top1 >= TOP1_A and x['n_late'] >= LATE_MIN_A and not x['tax_late']: t = 'A'
            elif x['n_late'] == 0 and x['dipped']: t = 'B'
            elif x['n_late'] == 0 and eflag: t = 'E'
            else: t = '?'
            labels.append(t)
            ep_rows.append(dict(company=c, start=e.start, end=e.end, type=t, top1=round(e.top1, 3),
                                n_sync=int(e.n_sync), e_flag=eflag, **x))
        n_c = labels.count('C?')
        labels = [('C' if n_c >= SPLIT_EPIS_C else '?') if t == 'C?' else t for t in labels]
        if labels:
            vc = pd.Series(labels).value_counts(); t, conf = vc.index[0], float(vc.iloc[0] / len(labels))
            if t == '?': conf = 0.0
        else:
            t, conf = ('E', 0.6) if eflag else ('нет эпизодов', 0.0)
        tax = any(r['tax_late'] for r in ep_rows if r['company'] == c)
        prod, moment = ACTION.get(t, ('—', '—'))
        if conf < ASK: prod, moment = 'вопрос клиенту вместо оффера', '—'
        if tax and t in 'ABC': prod = 'кредит не предлагаем → сигнал менеджеру и риску'
        res.append(dict(company=c, type=t, confidence=round(conf, 2), stable=conf >= STABLE,
                        n_episodes=len(labels), soft_text=ASK <= conf < STABLE, product=prod, moment=moment))
    return pd.DataFrame(res), pd.DataFrame(ep_rows)


# ================================================================ синтетика для самотеста
def make_synthetic(n_per_type=30, n_d_groups=5, d_group_size=6, jitter=1, amt_noise=0.05, seed=0):
    """Генерирует компании с ЗАЛОЖЕННЫМ поведением A–E. Возвращает tx, bal, истинные типы."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range('2026-05-04', periods=130)
    tx, truth, init = [], {}, {}
    pay_days = list(range(5, 130, 10))           # крупный покупатель платит раз в 10 рабочих дней (2 раза в месяц)
    delayed = {4: 8, 9: 8}                         # 5-й и 10-й платёж приходят на 8 рабочих дней позже

    def J(): return int(rng.integers(-jitter, jitter + 1)) if jitter else 0
    def A(x): return float(x * (1 + rng.normal(0, amt_noise)))
    def add(day, src, dst, amt, kind):
        tx.append((days[min(max(day, 0), len(days) - 1)], src, dst, A(amt), kind))

    def company(c, t, payer, behave):
        truth[c] = t
        init[c] = {'A': 4e6, 'B': 12e6, 'C': 8e6, 'D': 4e6, 'E': 70e6}[t if t != 'D' else 'D']
        if t == 'D' and behave == 'B': init[c] = 12e6
        for k, d0 in enumerate(pay_days):
            arr = d0 + delayed.get(k, 0)
            add(arr + (J() if k not in delayed else 0), payer, c, 10e6, 'buyer')
            for m in range(3): add(d0 + 1 + m + J(), f'{c}_minor{m}', c, 0.75e6, 'buyer')
            in_ep = k in delayed
            for s in range(4):                       # 4 регулярных поставщика по 2,7 млн, через 2–5 дней после покупателя
                due = d0 + 2 + s
                if in_ep and behave == 'A':
                    add(arr + 1 + s, c, f'{c}_sup{s}', 2.7e6, 'supplier')                  # сдвигает поставщиков
                elif in_ep and behave == 'C' and s < 3:
                    parts = int(rng.integers(2, 4)); w = rng.dirichlet(np.ones(parts) * 3)
                    for q in range(parts):                                                 # дробит
                        add(due + int(q * (arr - due) / parts), c, f'{c}_sup{s}', 2.7e6 * w[q], 'supplier')
                else:
                    add(due + J(), c, f'{c}_sup{s}', 2.7e6, 'supplier')                     # платит в срок
            add(d0 + 3, c, f'{c}_staff', 1e6, 'salary')                                     # зарплата в срок
        for d0 in range(12, 130, 21): add(d0, c, 'FNS', 0.4e6, 'tax')                       # налоги в срок

    i = 0
    for t in 'ABCE':
        for _ in range(n_per_type):
            company(f'U{i}', t, f'P{i}', t); i += 1
    for g in range(n_d_groups):                     # D: общий покупатель задерживает всем сразу
        for _ in range(d_group_size):
            company(f'U{i}', 'D', f'PD{g}', rng.choice(['A', 'B'])); i += 1

    tx = pd.DataFrame(tx, columns=['date', 'src', 'dst', 'amt', 'kind'])
    rows = []
    for c in truth:                                 # остаток на конец дня = начальный + приход − расход
        inn = tx[tx.dst == c].groupby('date').amt.sum(); out = tx[tx.src == c].groupby('date').amt.sum()
        flow = inn.reindex(days, fill_value=0) - out.reindex(days, fill_value=0)
        rows.append(pd.DataFrame({'date': days, 'company': c, 'balance': init[c] + flow.cumsum().values}))
    return tx, pd.concat(rows, ignore_index=True), pd.Series(truth, name='true')


if __name__ == '__main__':
    noisy = '--noisy' in sys.argv
    tx, bal, truth = make_synthetic(jitter=2 if noisy else 1, amt_noise=0.15 if noisy else 0.05)
    res, eps = classify(tx, bal)
    res = res.set_index('company').join(truth)
    print(f'компаний {len(res)}, платежей {len(tx)}, эпизодов задержки {len(eps)}'
          f'{"  (сильный шум: ±2 дня, ±15% сумм)" if noisy else ""}')
    print('\nматрица ошибок (строки — заложено, столбцы — нашли правила):')
    print(pd.crosstab(res.true, res.type).to_string())
    acc = float((res.true == res.type).mean())
    print(f'\nсовпало: {acc:.1%} · устойчивых (≥70% эпизодов): {res.stable.mean():.0%}')
    print('\nпример выхода:\n', res.groupby('type').head(1)[['type', 'confidence', 'n_episodes', 'product', 'moment']].to_string())
    print('\nНапоминание: это проверка кода на заложенном поведении, а не проверка гипотезы о типах.')
    if not noisy:
        assert acc >= 0.9, 'правила не находят заложенное поведение — баг в коде'
