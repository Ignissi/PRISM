# -*- coding: utf-8 -*-
"""PRISM · проверка всех цифр со слайдов на обезличенной выгрузке кейса.
Запуск: python3 verify_facts.py <папка_с_Uid_csv> [выход.json]  (≈2 мин)."""
import sys, os, json, numpy as np, pandas as pd
R=(sys.argv[1] if len(sys.argv)>1 else 'data_raw').rstrip('/')+'/'
OUT=sys.argv[2] if len(sys.argv)>2 else 'verify_facts.json'
u=pd.read_csv(R+'Uid_data.csv',sep=';',encoding='cp1251',low_memory=False)
n_rows=len(u)
u['_cl']=(u.CL_TYPE=='CLIENT').astype(int)
u=u.sort_values(['_cl','REVENUE_COMPANY'],ascending=False).drop_duplicates('SYNTHETIC_U').drop(columns='_cl').set_index('SYNTHETIC_U')
p=pd.read_csv(R+'Uid_payment.csv',sep=';',encoding='cp1251',decimal=',').rename(columns={'PAYER':'src','BENEFICIARY':'dst','PAY_AMT':'amt','PAY_CNT':'cnt'})
self_share=float(p.loc[p.src==p.dst,'amt'].sum()/p.amt.sum())
p=p[p.src!=p.dst]
grp=u.GROUP_ID.where(u.GROUP_ID!='group_NAN')
p['gs']=grp.reindex(p.src).values; p['gd']=grp.reindex(p.dst).values
p['intra']=(p.gs==p.gd)&p.gs.notna()
has=set(p.src)|set(p.dst)
U=u[u.index.isin(has)]
seg=U[(U.REVENUE_COMPANY>=5e8)&(U.REVENUE_COMPANY<=1e10)]
out={'строк_в_Uid_data':n_rows,'компаний_после_дедупликации':len(u),'компаний_с_платежами':len(U),'сегмент_0.5_10_млрд_с_платежами':len(seg),
     'доля_самопереводов_в_сумме_платежей':round(self_share,3)}
out['сегмент_доля_в_группах']=round(float(seg.GROUP_ID.ne('group_NAN').mean()),3)
# зависимость от одного плательщика
inc=p.groupby(['dst','src']).amt.sum().reset_index()
tot=inc.groupby('dst').amt.sum(); top=inc.groupby('dst').amt.max()
share=(top/tot).reindex(seg.index)
out['сегмент_с_поступлениями']=int(share.notna().sum())
out['доля_крупнейшего_плательщика>=50%_от_компаний_с_поступлениями']=round(float((share>=0.5).sum()/share.notna().sum()),3)
out['доля_крупнейшего_плательщика>=50%_от_всего_сегмента']=round(float((share>=0.5).sum()/len(seg)),3)
# то же без внутригрупповых поступлений (только внешний покупатель)
ext=p[~p.intra].groupby(['dst','src']).amt.sum().reset_index()
tot_e=ext.groupby('dst').amt.sum(); top_e=ext.groupby('dst').amt.max()
sh_e=(top_e/tot_e).reindex(seg.index)
out['без_внутригрупповых: доля>=50%_от_компаний_с_внешними_поступлениями']=round(float((sh_e>=0.5).sum()/sh_e.notna().sum()),3)
# клиенты банка в сегменте
cl=seg[seg.CL_TYPE=='CLIENT']
out['сегмент_клиентов_банка']=len(cl)
dep=share.reindex(cl.index)>=0.5
out['клиенты_сегмента_зависимые_(>=50%)']=int(dep.sum())
reg=cl.REGION.astype(str)
msk=reg.str.contains('Москва',case=False)&~reg.str.contains('обл',case=False)
out['регион_пример_значений']=reg.value_counts().index[:5].tolist()
out['клиенты_сегмента_Москва']=int(msk.sum())
out['клиенты_сегмента_Москва_зависимые']=int((dep&msk).sum())
# поступления клиентов сегмента от других клиентов Альфы
isclient=u.CL_TYPE.eq('CLIENT')
pin=p[p.dst.isin(cl.index)]
out['доля_поступлений_клиентов_сегмента_от_клиентов_Альфы']=round(float(pin.loc[isclient.reindex(pin.src).fillna(False).values,'amt'].sum()/pin.amt.sum()),3)
# хабы
big=inc[inc.dst.isin(cl.index)].copy(); big['sh']=big.amt/big.dst.map(tot)
hub=big[big.sh>=0.3].groupby('src').dst.nunique()
out['плательщиков_с_5+_зависимыми_клиентами(>=30%)']=int((hub>=5).sum()); out['крупнейший_хаб_клиентов']=int(hub.max())
# группы и ОКВЭД
g=seg[seg.GROUP_ID!='group_NAN']
gm=u[u.GROUP_ID.isin(g.GROUP_ID.unique())]
nok=gm.groupby('GROUP_ID').MAINOKVED_CODE.apply(lambda s:s.astype(str).str[:2].nunique())
sz=gm.groupby('GROUP_ID').size()
out['группы_сегмента_из_2+_с_разными_ОКВЭД2']=round(float((nok[sz>=2]>1).mean()),3)
json.dump(out,open(OUT,'w'),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=1))
