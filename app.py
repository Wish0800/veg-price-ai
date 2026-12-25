"""蔬果價格預測與 AI 划算料理推薦系統(Streamlit)。執行: streamlit run app.py"""
import json as _json
import os
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title='蔬果價格預測與划算料理推薦', layout='wide')

CSS = """@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,400;1,500&family=Noto+Serif+TC:wght@400;500;700&display=swap');
:root{--bg:#e9e5cc;--paper:#f4f0de;--ink:#33411d;--ink2:#5d6a3e;--line:#c4be96;--clay:#9a5b34}
.stApp{background:var(--bg);color:var(--ink);font-family:'Noto Serif TC','Songti TC','PMingLiU',serif}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#dedab9;border-right:1px solid var(--line)}
h1,h2,h3,h4{font-family:'Cormorant Garamond','Noto Serif TC',serif!important;color:var(--ink)!important;font-weight:600!important;letter-spacing:.02em}
.hero{padding:1.4rem 0 .8rem;border-bottom:1px solid var(--line);margin-bottom:1.2rem}
.hero .en{font-family:'Cormorant Garamond',serif;font-style:italic;font-size:1.3rem;color:var(--clay);letter-spacing:.04em}
.hero h1{font-size:2.9rem;line-height:1.25;margin:.2rem 0 .6rem;padding:0}
.hero p{color:var(--ink2);margin:0;font-size:.98rem}
.stTabs [data-baseweb="tab-list"]{gap:1.4rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{letter-spacing:.08em;color:var(--ink2)}
.stTabs [aria-selected="true"]{color:var(--ink);font-weight:700}
.stTabs [data-baseweb="tab-highlight"]{background:var(--clay)}
[data-testid="stMetric"]{background:var(--paper);border:1px solid var(--line);border-radius:3px;padding:.9rem 1.1rem}
[data-testid="stMetricValue"]{font-size:1.9rem}
[data-testid="stMetricLabel"]{color:var(--ink2);letter-spacing:.05em}
.stButton>button,.stDownloadButton>button{border-radius:2px;letter-spacing:.1em;border:1px solid var(--ink);background:var(--ink);color:var(--paper)}
.stButton>button:hover{background:var(--clay);border-color:var(--clay);color:var(--paper)}
[data-testid="stAlert"]{background:var(--paper);border:1px solid var(--line);border-left:4px solid var(--clay);border-radius:3px;color:var(--ink)}
[data-testid="stImage"] img{mix-blend-mode:multiply}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:3px;background:var(--paper)}
hr{border-color:var(--line)!important}
.orn{text-align:center;color:var(--clay);letter-spacing:.6em;margin:.4rem 0}
"""
st.markdown(f'<style>{CSS}</style>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _static():
    return core.load_static()


@st.cache_data(show_spinner=False)
def _history():
    return core.load_history()


@st.cache_data(show_spinner=False)
def _latest():
    return core.load_latest()


@st.cache_resource(show_spinner='載入模型中…')
def _models(metrics_json):
    return core.load_models(_json.loads(metrics_json))


@st.cache_data(show_spinner=False)
def _backtest():
    d = pd.read_csv(core.P('out', 'test_predictions.csv'), parse_dates=['date'])
    d['target_date'] = d.date + pd.Timedelta(days=7)
    return d


def gemini_key():
    try:
        k = st.secrets['GEMINI_API_KEY']
        if k:
            return str(k)
    except Exception:
        pass
    return os.environ.get('GEMINI_API_KEY', '')


items, metrics = _static()
hist = _history()
latest, src = _latest()
reg, clf, model_msg = _models(_json.dumps(metrics, ensure_ascii=False))
table = core.predict_table(latest, items, reg, clf, hist)
as_of = pd.Timestamp(latest.date.max())
target = as_of + pd.Timedelta(days=7)
WEEK = f'{as_of.month}/{as_of.day}～{target.month}/{target.day}'      # 示範週

# ---------------- 側邊欄 ----------------
with st.sidebar:
    st.header('設定')
    cat_filter = st.radio('類別', ['全部', '蔬菜', '水果'], horizontal=True)
    st.caption(f'示範週:**{WEEK}**\n\n預測基準日:**{as_of:%Y-%m-%d}**\n\n預測目標日:**{target:%Y-%m-%d}**(7 天後)')
    st.divider()
    st.caption(model_msg)
    if src == 'features_last':
        st.caption('本站以固定的示範週展示,不是即時行情。')

view = table if cat_filter == '全部' else table[table.category == cat_filter]

st.markdown(f"""<div class="hero"><div class="en">✦ 第AO5組別 ✦</div>
<h1>蔬果價格預測<br>與划算料理推薦</h1>
<p>用 2 年的農業部批發行情,預測 7 天後價格、預警大漲,再推薦划算又營養的料理。示範週:{WEEK}。價格為批發價(元/公斤),非零售價。</p></div>""",
            unsafe_allow_html=True)

t1, t2, t3, t4, t5 = st.tabs(['示範週划算榜', '單一品項', '料理推薦', '模型表現', '資料與說明'])

# ---------------- 1 划算榜 ----------------
with t1:
    c1, c2, c3 = st.columns(3)
    best = view.iloc[0]
    c1.metric('最划算品項', best.common_name)
    c1.caption(f'預測 {best.pred_price7:.1f} 元,近一年平均 {best.ma365:.1f} 元,便宜 {(1 - best.cheap_index) * 100:.0f}%')
    c2.metric('漲價預警品項數', int(view.alert.sum()), help='模型判斷 7 天後漲幅可能超過 40% 的品項;測試期約每 4 次預警有 1 次真的大漲')
    c3.metric('平均預測漲跌', f'{view.pred_chg.mean() * 100:+.1f}%')
    _names = '、'.join(view[view.alert].common_name)
    st.markdown(f'**漲價預警品項:** {_names if _names else "目前沒有"}')
    st.markdown('**划算指數 = 預測價 ÷ 近一年平均價**,小於 1 代表比平常便宜;表格由最划算排起。'
                '「比去年同期」可以分辨是真的便宜,還是當季本來就便宜。')
    show = pd.DataFrame({
        '品項': view.common_name, '類別': view.category,
        '目前價(元/kg)': view.price.round(1), '預測 7 天後(元/kg)': view.pred_price7.round(1),
        '近一年平均價(元/kg)': view.ma365.round(1), '比平均便宜(%)': ((1 - view.cheap_index) * 100).round(0),
        '去年同期均價(元/kg)': view.ly_price.round(1), '比去年同期便宜(%)': ((1 - view.pred_price7 / view.ly_price) * 100).round(0),
        '划算指數': view.cheap_index.round(2), '預測漲跌(%)': (view.pred_chg * 100).round(1), '漲價風險': view.risk, '預警': np.where(view.alert, '▲ 可能大漲', ''),
        '可食部位預測價(元/kg)': view.edible_price.round(1),
        '備註': np.where(view.low_vol_today, '△ 當天交易量偏低,價格較不穩', '')})
    st.dataframe(show, hide_index=True, height=520)
    st.caption('「便宜(%)」為負數代表比較貴。去年同期均價為目標日往前一年、前後各 14 天的平均。'
               '「可食部位預測價」已扣掉廢棄率(菜根、果皮等)。預警門檻依驗證集上 F1 最佳的分數設定,寧可多警示一些。')

# ---------------- 2 單一品項 ----------------
with t2:
    names = view.common_name.tolist()
    pick = st.selectbox('選擇品項', names)
    r = table[table.common_name == pick].iloc[0]
    it = items[items['常用名稱'] == pick].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric('目前價', f'{r.price:.1f} 元/kg')
    m2.metric('預測 7 天後', f'{r.pred_price7:.1f} 元/kg', f'{r.pred_chg * 100:+.1f}%', delta_color='inverse')
    m3.metric('近一年平均價', f'{r.ma365:.1f} 元/kg')
    m4.metric('漲價風險', r.risk)
    _cmp = lambda base: f'{"便宜" if r.pred_price7 < base else "貴"} {abs(1 - r.pred_price7 / base) * 100:.0f}%'
    _ly = f';比去年同期均價({r.ly_price:.1f} 元/kg){_cmp(r.ly_price)}' if pd.notna(r.ly_price) else ''
    st.markdown(f'預測價比近一年平均**{_cmp(r.ma365)}**(划算指數 {r.cheap_index:.2f}){_ly}。')
    _bt = _backtest()
    _rate = _bt.groupby(core.risk_level(_bt.p_up, clf['threshold'])).y_up20.mean() * 100
    st.caption(f'漲價風險分級在測試期的實際大漲比例:高 {_rate["高"]:.0f}%、中 {_rate["中"]:.0f}%、低 {_rate["低"]:.0f}%。')
    h = hist[hist.code == r['item']].sort_values('date')
    # 基準日之後的價格不畫,否則預測線會被切斷
    h = h[(h.date >= as_of - pd.Timedelta(days=120)) & (h.date <= as_of)].set_index('date')['price']
    cdf = pd.DataFrame({'實際價格': h})
    cdf.loc[target, '預測價格'] = r.pred_price7
    if as_of in cdf.index:
        cdf.loc[as_of, '預測價格'] = cdf.loc[as_of, '實際價格']
    elif len(cdf.dropna(subset=['實際價格'])):
        cdf.loc[cdf['實際價格'].last_valid_index(), '預測價格'] = cdf['實際價格'].dropna().iloc[-1]
    st.line_chart(cdf.sort_index(), color=['#5d6a3e', '#9a5b34'])
    st.caption('橄欖綠為基準日前 120 天的實際批發價;磚紅色是從基準日連到 7 天後的預測點。')
    a, b = st.columns(2)
    with a:
        st.subheader('營養(每 100 克)')
        nut = pd.DataFrame({'營養素': [lab for _, lab in core.NUTR], '含量': [float(it[c]) for c, _ in core.NUTR]})
        st.dataframe(nut, hide_index=True)
        st.caption(f'營養群:**{r.cluster_name}**;廢棄率 {it["廢棄率%"]:.0f}%;營養樣品數 {int(it["營養樣品數"])}')
    with b:
        st.subheader('更便宜的營養替代品')
        alt = core.alternatives(pick, table, items)
        if alt.empty:
            st.info('同營養群裡目前沒有明顯更便宜(省 10% 以上)的替代品。')
        else:
            st.dataframe(pd.DataFrame({'替代品': alt.common_name, '預測價(元/kg)': alt.pred_price7.round(1),
                                       '可食價(元/kg)': alt.edible_price.round(1), '省下(%)': (alt.saving * 100).round(0),
                                       '營養相似度(越小越像)': alt.nutri_dist.round(2)}), hide_index=True)
            st.caption('依 K-means 營養分群,在同一群裡找營養最接近、可食價更便宜的品項。')

# ---------------- 3 料理推薦 ----------------
with t3:
    st.markdown('依預測挑出**划算且沒有漲價預警**的蔬果,請 Gemini 推薦料理。')
    pool = table[~table.alert]
    default = pool.common_name.head(4).tolist()
    picks = st.multiselect('食材(預設為最划算的 4 樣,可自行增減)', table.common_name.tolist(), default=default)
    c1, c2, c3 = st.columns(3)
    people = c1.number_input('人數', min_value=1, max_value=10, value=2)
    budget = c2.number_input('買菜預算(元)', min_value=50, max_value=2000, value=300, step=50,
                              help='只計算上面選的蔬果,不含肉、蛋、豆製品和調味料;以批發價估算,市場零售價通常更高')
    diet = c3.selectbox('飲食', ['無限制', '全素', '少油少鹽', '高蛋白'],
                        help='全素:不含肉、海鮮、蛋、奶,也不含蔥、蒜、韭菜、洋蔥等五辛')
    taste = st.text_input('口味偏好', value='清淡家常')
    go = st.button('產生料理推薦', type='primary')
    if go:
        picks, _bad = core.usable_picks(picks, diet)
        if _bad:
            st.info(f'全素不使用五辛,已排除:{"、".join(_bad)}')
        if not picks:
            st.warning('請先選至少一種可用的食材。')
        else:
            key = gemini_key()
            prompt = core.build_prompt(picks, table, items, int(people), int(budget), diet, taste)
            text = None
            if key:
                with st.spinner('Gemini 思考中…'):
                    try:
                        text = core.call_gemini(prompt, key)
                    except RuntimeError as e:
                        st.warning(f'{e}\n\n已改用備援推薦。')
            if text:
                st.markdown(text)
                st.caption('以上由 Gemini 生成;花費只含所選蔬果,以預測批發價估算,市場零售價通常更高,僅供參考。')
            else:
                if not key:
                    st.info('目前無法使用 Gemini,以下是規則式備援推薦(非 AI 生成)。')
                for line in core.fallback_recipes(picks, table):
                    st.markdown('- ' + line)
            with st.expander('送給 Gemini 的提示詞'):
                st.code(prompt)

# ---------------- 4 模型表現 ----------------
with t4:
    st.subheader('價格預測:模型 vs 基準(測試期,模型沒看過)')
    rows = []
    for meth, d in metrics['迴歸'].items():
        for scope in ('全部', '蔬菜', '水果'):
            rows.append({'方法': meth, '範圍': scope, 'MAE(元/kg)': round(d[scope]['MAE'], 2), 'MAPE(%)': round(d[scope]['MAPE%'], 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    mm, bb = metrics['迴歸']['模型']['全部'], metrics['迴歸']['基準:今天價格']['全部']
    st.success(f'相較「今天價格當預測」的基準,MAE 降低 {(1 - mm["MAE"] / bb["MAE"]) * 100:.0f}%({bb["MAE"]:.2f} → {mm["MAE"]:.2f} 元/kg)。')
    st.subheader('漲價預警(7 天後漲超過 40%)')
    cl = pd.DataFrame(metrics['分類']).T[['Precision', 'Recall', 'F1', 'PR-AUC', 'ROC-AUC']].round(3)
    st.dataframe(cl)
    st.caption(f'測試期漲價事件比例約 {metrics["分類"]["模型"]["事件比例"] * 100:.1f}%,PR-AUC 的隨機水準約等於此比例。')
    f = st.columns(2)
    for col, fn in zip(f * 2, ['fig1_compare.png', 'fig2_pr_curve.png', 'fig3_importance.png', 'fig5_clusters.png']):
        p = core.P('figures', fn)
        if os.path.exists(p):
            col.image(p)
    st.subheader('回測:選品項看預測 vs 實際')
    bt = _backtest()
    opts = sorted(bt.common_name.unique())
    nm = st.selectbox('品項(回測)', opts, index=opts.index('小黃瓜') if '小黃瓜' in opts else 0)
    d = bt[bt.common_name == nm].sort_values('target_date').set_index('target_date')
    _e = lambda g, col: (g[col] - g.y_price7).abs().mean()
    _win = sum(_e(g, 'pred_price7') < _e(g, 'base_naive') for _, g in bt.groupby('common_name'))
    st.caption(f'{nm}:模型平均誤差 {_e(d, "pred_price7"):.2f} 元/kg,直接用今天價格 {_e(d, "base_naive"):.2f} 元/kg。'
               f'{len(opts)} 個品項中有 {_win} 個是模型較準。')
    st.line_chart(d[['y_price7', 'pred_price7', 'base_naive']].rename(
        columns={'y_price7': '實際價格', 'pred_price7': '模型預測(7 天前預測)', 'base_naive': '基準:今天價格'}),
        color=['#33411d', '#9a5b34', '#b9b48f'])

# ---------------- 5 資料與說明 ----------------
with t5:
    st.markdown(f"""
### 資料來源
- **價格**:農業部「農產品交易行情」開放資料 API(產品日交易行情),6 個主要市場(西螺、台北一、台北二、高雄、板橋、屏東),
  同品項多市場依交易量加權平均,2024-11 至 {as_of:%Y-%m}。共 43 種蔬果。
- **營養**:衛福部食藥署食品成分資料庫(每 100 克),依品名對應。
- **天氣**:Open-Meteo 歷史天氣(再分析資料,非氣象站實測),只使用基準日以前的天氣,取雲林、彰化、屏東、台北、高雄平均。

### 做法
- 特徵:近期價格與移動平均、划算指數、交易量、星期與季節、節慶、近 7 天雨量與陣風。
- 預測:梯度提升模型預測「7 天後相對今天的漲跌」,再換算成價格;另一個模型預測「7 天後是否漲超過 40%」。
- 評估:嚴格依時間切分(前段訓練、中段驗證、最後約半年測試),與兩個簡單基準比較。
- 分群:8 種營養素標準化後 K-means(k=6),同群內找營養相近、較便宜的替代品。

### 限制
- 批發價不等於零售價;颱風、疫病等突發事件難以預測。
- 低交易量日(例如週一、部分週四)價格較雜訊。
- 資料只有約 2 年,季節規律學得有限;預測是輔助參考,不是保證。

### AI 使用揭露
本專題的程式與文件撰寫過程使用 Claude 協助;料理推薦使用 Gemini 生成,未提供金鑰時為規則式備援。模型結果均由實際資料訓練並評估。
""")
