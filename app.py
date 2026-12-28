import json
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import gw_sim as model

RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'

st.set_page_config(page_title='API Gateway — результаты', page_icon='', layout='wide')
st.title('Имитационная модель API Gateway')
st.caption('Сравнение схемы А — агрегирование на шлюзе — и схемы Б — агрегирование в отдельном сервисе.')

def load(name):
    with open(RESULTS / f'res_{name}.json', encoding='utf-8') as f:
        return json.load(f)

def metric(row, key):
    v = row.get(key, [None])
    return v[0] if isinstance(v, list) else v

def ci(row, key):
    v = row.get(key, [0, 0])
    return v[1] if isinstance(v, list) and len(v) > 1 else 0

def series_frame(d, x, xlabel):
    rows=[]
    for scheme in ['A','B']:
        for xv,row in zip(d[x], d[scheme]):
            rows.append({'Фактор':xv, 'Схема':scheme, 'p95, мс':metric(row,'p95'), 'PSLO, %':100*metric(row,'slo'), 'Отказы, %':100*metric(row,'rej'), 'Доля частичных, %':100*metric(row,'deg')})
    return pd.DataFrame(rows), xlabel

with st.sidebar:
    st.header('Эксперимент')
    names={'e1':'E1 — всплеск нагрузки','e2':'E2 — интенсивность потока','e3':'E3 — число подзапросов','e4':'E4 — распределение ядер','e5':'E5 — состав потока','e6':'E6 — замедление Recs','e7':'E7 — срок агрегирования'}
    exp=st.selectbox('Серия', list(names), format_func=lambda x:names[x])
    run_now = st.button('▶ Запустить выбранный эксперимент', type='primary')

if run_now:
    runners = {
        'e1': model.exp_e1,
        'e2': model.exp_e2,
        'e3': model.exp_e3,
        'e4': model.exp_e4,
        'e5': model.exp_e5,
        'e6': model.exp_e6,
        'e7': model.exp_e7,
    }
    with st.status(f'Выполняется {names[exp]}...', expanded=True) as status:
        try:
            runners[exp]()
            model.plot_all()
            status.update(label='Эксперимент завершён', state='complete')
            st.success('Новые JSON и графики сохранены в results/ и figures/.')
        except Exception as exc:
            status.update(label='Ошибка запуска', state='error')
            st.exception(exc)

try:
    d=load(exp)
except FileNotFoundError:
    st.error(f'Не найден results/res_{exp}.json. Запусти эксперимент кнопкой слева.')
    st.stop()
if exp == 'e1':
    st.subheader('Всплеск нагрузки')
    st.write('Поток возрастает с 350 до 700 запросов в секунду на интервале 20–35 с.')
    cols=st.columns(3)
    for col, label, key in zip(cols,['Схема А','Схема Б, 2+4','Схема Б, 3+3'],['A','B','B33']):
        r=d[key]
        if isinstance(r, dict) and 'ts' in r and r['ts'].get('lat'):
            lat = np.asarray(r['ts']['lat'], dtype=object)
            lat = [float(x) for item in lat for x in (item if isinstance(item, (list, tuple, np.ndarray)) else [item]) if x is not None]
            p95 = np.percentile(lat, 95) if lat else 0
            col.metric(label, f"p95 {p95:.1f} мс")
    img=FIGURES/'fig_dyn.png'
    if img.exists(): st.image(str(img), caption='Динамика показателей при всплеске нагрузки', use_container_width=True)
    st.caption('Подробные значения серии приведены в отчёте и в файлах results/res_e1.json.')
else:
    if exp=='e2': dframe,xlabel=series_frame(d,'loads','Интенсивность потока, запр./с')
    elif exp=='e3': dframe,xlabel=series_frame(d,'dM','Сдвиг числа подзапросов')
    elif exp=='e4':
        rows=[]
        for lam in d['lams']:
            for split,row in zip(d['split'],d['B'][str(lam)]): rows.append({'Фактор':f'{split}+{6-split}','Схема':f'Б, λ={int(lam)}','p95, мс':metric(row,'p95'),'PSLO, %':100*metric(row,'slo'),'Отказы, %':100*metric(row,'rej'),'Доля частичных, %':100*metric(row,'deg')})
        dframe,xlabel= pd.DataFrame(rows),'Распределение ядер шлюз+агрегатор'
    elif exp=='e5': dframe,xlabel=series_frame(d,'ps','Доля одиночных вызовов')
    elif exp=='e6': dframe,xlabel=series_frame(d,'ks','Замедление Recs, раз')
    else: dframe,xlabel=series_frame(d,'ds','Срок агрегирования D, мс')
    st.subheader(names[exp])
    tabs=st.tabs(['Графики','Таблица'])
    with tabs[0]:
        choice=st.selectbox('Показатель', ['p95, мс','PSLO, %','Отказы, %','Доля частичных, %'])
        fig,ax=plt.subplots(figsize=(10,4.5))
        for scheme,g in dframe.groupby('Схема'):
            ax.plot(g['Фактор'],g[choice],marker='o',label=scheme)
        ax.set_xlabel(xlabel);ax.set_ylabel(choice);ax.grid(alpha=.3);ax.legend();fig.tight_layout();st.pyplot(fig, use_container_width=True)
        image_map={'e2':'fig_load.png','e3':'fig_fan.png','e4':'fig_split.png','e5':'fig_mix.png','e6':'fig_recs.png','e7':'fig_deadline.png'}
        img=FIGURES/image_map[exp]
        if img.exists():st.image(str(img),caption='Графики из отчёта',use_container_width=True)
    with tabs[1]: st.dataframe(dframe, use_container_width=True, hide_index=True)

st.divider()
st.subheader('Ключевые выводы')
col1,col2=st.columns(2)
col1.metric('Предельная производительность схемы А','643 запр./с')
col2.metric('Предельная производительность схемы Б','545 запр./с')
st.write('Схема А обычно обеспечивает меньшую задержку и большую общую пропускную способность. Схема Б позволяет изолировать одиночные запросы при перегрузке агрегирования, но требует правильного распределения ядер.')
