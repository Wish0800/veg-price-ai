"""app 的核心邏輯(和介面分開,方便測試):載入資料與模型、產生預測表、找替代品、料理推薦(Gemini + 備援)。"""
import json, os, urllib.error, urllib.request, warnings
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(HERE, *a)
DROP = {'date', 'item', 'code', 'name', 'common_name', 'category', 'split', 'y_price7', 'y_ret7', 'y_up20', 'y_low_volume',
        'ty_days_to_start', 'ty_active', 'ty_days_since_end'}   # 和 train_models.py 的預設一致


def load_static():
    items = pd.read_csv(P('data', 'item_map.csv'))
    cl = pd.read_csv(P('out', 'clusters.csv'))[['amis_base', 'cluster', 'cluster_name'] + [f'z{i}' for i in range(8)]]
    items = items.merge(cl, on='amis_base')
    metrics = json.load(open(P('out', 'metrics.json'), encoding='utf-8'))
    return items, metrics


def load_history():
    return pd.read_csv(P('data', 'daily_prices.csv'), parse_dates=['date'])


def load_latest():
    """每個品項「最新一天」的特徵。優先用 data/features_latest.csv(build_features.py --latest-out 產生,可預測到未來);
    沒有的話退而求其次,用 features.csv 每個品項的最後一列(資料截止日 = 那一天)。"""
    f = P('data', 'features_latest.csv')
    src = 'latest'
    if os.path.exists(f):
        d = pd.read_csv(f, parse_dates=['date'])
    else:
        d = pd.read_csv(P('data', 'features.csv'), parse_dates=['date'])
        d = d.sort_values('date').groupby('item').tail(1)
        src = 'features_last'
    return d.reset_index(drop=True), src


def _make_models(n_reg, n_clf, cat_idx):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    reg = HistGradientBoostingRegressor(max_iter=n_reg, learning_rate=0.04, max_leaf_nodes=24, min_samples_leaf=60,
                                        l2_regularization=2.0, categorical_features=cat_idx, random_state=42)
    clf = HistGradientBoostingClassifier(max_iter=n_clf, learning_rate=0.04, max_leaf_nodes=24, min_samples_leaf=60,
                                         l2_regularization=2.0, categorical_features=cat_idx, class_weight='balanced', random_state=42)
    return reg, clf


def _prep(df, item_id):
    df = df.copy()
    df['item_id'] = df['item'].map(item_id)
    df['is_fruit'] = (df['category'] == '水果').astype(int)
    return df


def retrain(metrics):
    """模型檔讀不了(例如 scikit-learn 版本不同)時,用 features.csv 重訓,約十幾秒。"""
    df = pd.read_csv(P('data', 'features.csv'), parse_dates=['date'])
    df = df[df.split.isin(['train', 'valid'])]
    item_id = {k: i for i, k in enumerate(sorted(df.item.unique()))}
    df = _prep(df, item_id)
    feats = [c for c in df.columns if c not in DROP]
    s = metrics['設定']
    reg, clf = _make_models(int(s['迴歸迭代數'] * 1.1) + 1, int(s['分類迭代數'] * 1.1) + 1, [feats.index('item_id')])
    reg.fit(df[feats], np.log(df.y_price7 / df.price).clip(-1.5, 1.5))
    clf.fit(df[feats], df.y_up20)
    return {'model': reg, 'features': feats, 'item_id': item_id}, {'model': clf, 'features': feats, 'item_id': item_id,
                                                                    'threshold': s['預警門檻(機率)']}


def load_models(metrics):
    """回傳 (reg, clf, 說明)。版本不合時自動重訓。"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')              # 版本警告也當成失敗
            r, c = joblib.load(P('models', 'reg_model.joblib')), joblib.load(P('models', 'clf_model.joblib'))
        return r, c, '載入已訓練模型'
    except Exception as e:                              # noqa
        r, c = retrain(metrics)
        return r, c, f'模型檔與目前環境不相容({type(e).__name__}),已用資料重新訓練'


def last_year_price(hist, code, target, half=14):
    """去年同期均價:預測目標日往前一年、前後各 14 天的平均批發價。"""
    c = target - pd.DateOffset(years=1)
    h = hist[(hist.code == code) & hist.date.between(c - pd.Timedelta(days=half), c + pd.Timedelta(days=half))]
    return h.price.mean()


def risk_level(p, threshold):
    """模型分數 → 高/中/低。分數因類別加權而偏高,不能當成真正的機率,所以只分級。"""
    return np.where(p >= threshold, '高', np.where(p >= 0.3, '中', '低'))


def predict_table(latest, items, reg, clf, hist):
    d = _prep(latest, reg['item_id'])
    X = d[reg['features']]
    d['pred_price7'] = d.price * np.exp(reg['model'].predict(X))
    d['p_up'] = clf['model'].predict_proba(d[clf['features']])[:, 1]
    d['alert'] = d.p_up >= clf['threshold']
    d['risk'] = risk_level(d.p_up, clf['threshold'])
    d['ly_price'] = [last_year_price(hist, i, t + pd.Timedelta(days=7)) for i, t in zip(d['item'], d.date)]
    d['cheap_index'] = d.pred_price7 / d.ma365                  # 划算指數:預測價 ÷ 近一年平均價(<1 比平常便宜)
    d['pred_chg'] = d.pred_price7 / d.price - 1
    t = d.merge(items[['amis_base', '廢棄率%', 'cluster', 'cluster_name']], left_on='item', right_on='amis_base', how='left')
    t['edible_price'] = t.pred_price7 / (1 - t['廢棄率%'].fillna(0).clip(upper=90) / 100)   # 可食部位每公斤預測價
    t['low_vol_today'] = t.low_volume_day.fillna(0).astype(int) == 1
    cols = ['common_name', 'category', 'cluster_name', 'date', 'price', 'pred_price7', 'pred_chg', 'cheap_index', 'ma365', 'ly_price', 'p_up', 'risk', 'alert',
            'edible_price', 'low_vol_today', 'item', 'cluster']
    return t[cols].sort_values('cheap_index').reset_index(drop=True)


def alternatives(name, table, items, n=3, min_saving=0.10):
    """同營養群、營養最相近、且預測可食價更便宜的品項。"""
    row = table[table.common_name == name]
    if row.empty:
        return pd.DataFrame()
    row = row.iloc[0]
    zc = [f'z{i}' for i in range(8)]
    z = items.set_index('常用名稱')[zc]
    cand = table[(table.cluster == row.cluster) & (table.common_name != name)].copy()
    cand['saving'] = 1 - cand.edible_price / row.edible_price
    cand['nutri_dist'] = [float(np.linalg.norm(z.loc[c].values - z.loc[name].values)) for c in cand.common_name]
    cand = cand[cand.saving >= min_saving].sort_values('nutri_dist').head(n)
    return cand[['common_name', 'pred_price7', 'edible_price', 'saving', 'nutri_dist']]


NUTR = [('kcal', '熱量kcal'), ('protein_g', '蛋白質g'), ('fiber_g', '纖維g'), ('vitC_mg', '維C mg'), ('vitA_IU', '維A IU'),
        ('ca_mg', '鈣mg'), ('fe_mg', '鐵mg'), ('k_mg', '鉀mg')]


def nutrition_line(r):
    return '、'.join(f'{lab}{r[c]:.0f}' if r[c] >= 10 else f'{lab}{r[c]:.1f}' for c, lab in NUTR)


# 全素不可用的食材(五辛);選「全素」時會自動排除
FIVE_PUNGENT = {'青蔥', '韭菜', '洋蔥'}
END_MARK = '【完】'      # 請 Gemini 最後輸出這個記號,用來判斷文字有沒有完整
_DIET_RULE = {
    '全素': '全素(純素):不可使用肉類、海鮮、蛋、奶、蜂蜜,也不可使用五辛(蔥、蒜、韭菜、蕗蕎、洋蔥);蛋白質請用豆腐、豆乾、豆皮、菇類等',
    '少油少鹽': '少油少鹽:以蒸、煮、燙、涼拌為主',
    '高蛋白': '高蛋白:每道菜搭配一種蛋白質食材',
}


def usable_picks(picks, diet):
    """回傳 (可用食材, 因飲食限制被排除的食材)。"""
    bad = [p for p in picks if diet == '全素' and p in FIVE_PUNGENT]
    return [p for p in picks if p not in bad], bad


def build_prompt(picks, table, items, people, budget, diet, taste):
    lines = []
    for nm in picks:
        t = table[table.common_name == nm].iloc[0]
        it = items[items['常用名稱'] == nm].iloc[0]
        lines.append(f'- {nm}({t.category}):預測批發價約 {t.pred_price7:.0f} 元/公斤,近一年平均 {t.ma365:.0f} 元/公斤'
                     f'(划算指數 {t.cheap_index:.2f},小於 1 表示比平常便宜);每100克營養:{nutrition_line(it)}')
    return ('你是台灣的家庭料理顧問。以下是依 AI 預測批發價挑出的划算蔬果(價格是預測值,僅供參考):\n'
            + '\n'.join(lines)
            + f'\n\n使用者條件:{people} 人份、買菜預算 {budget} 元、飲食:{_DIET_RULE.get(diet, diet)};口味偏好:{taste}。\n'
            '規則:\n'
            '1. 只推薦台灣家庭或餐廳常見、真實存在的料理,不要自創奇怪的搭配;食材彼此不適合時就分開做,不必硬湊在同一道。\n'
            '2. 標示為「水果」的食材只能直接吃、打果汁、做沙拉或甜點,不要煮湯或熱炒;鳳梨、木瓜若有常見的入菜做法則可以。\n'
            '3. 買菜預算只計算上面列出的蔬果,不含肉、蛋、豆製品與調味料;這些其他食材請標示「(另購)」,不要算進花費。\n'
            '4. 三道料理的蔬果花費合計不可超過買菜預算;花費=用量×上面的單價,請寫出用量。\n'
            '請用繁體中文推薦 3 道料理。每道請給:菜名、食材與用量(列出全部食材,包含另購的)、3~5 步簡短作法、'
            '一句話營養重點(要引用上面的營養數字)、蔬果花費。最後用一句話提醒哪些食材適合多買。'
            f'回答簡潔,不要寒暄。全部寫完後,最後一行只輸出 {END_MARK}')


def _gemini_once(prompt, api_key, model, timeout):
    """呼叫一次,回傳 (文字, 結束原因)。回應可能分成好幾段(parts),要全部接起來,只取第一段會缺字。"""
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    body = json.dumps({'contents': [{'parts': [{'text': prompt}]}],
                       'generationConfig': {'maxOutputTokens': 8192}}).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json', 'x-goog-api-key': api_key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        js = json.loads(r.read().decode('utf-8'))
    cand = (js.get('candidates') or [{}])[0]
    parts = (cand.get('content') or {}).get('parts') or []
    text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
    return text, cand.get('finishReason', '未知')


def call_gemini(prompt, api_key, model=None, timeout=60, tries=2):
    """直接呼叫 Gemini REST API(不用額外套件)。文字不完整時自動重試,仍不完整或失敗則丟出 RuntimeError。"""
    model = model or os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash-lite')
    reason = ''
    try:
        for _ in range(tries):
            text, reason = _gemini_once(prompt, api_key, model, timeout)
            if END_MARK in text:
                return text.split(END_MARK)[0].rstrip()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Gemini 回傳錯誤 {e.code}:{e.read().decode("utf-8", "replace")[:200]}')
    except Exception as e:                               # noqa
        raise RuntimeError(f'呼叫 Gemini 失敗:{type(e).__name__}: {e}')
    raise RuntimeError(f'Gemini 的回覆不完整(結束原因:{reason})。')


# 備援食譜:每個品項各自對應一道常見做法;調味都不含蛋奶與蔥蒜,全素也能用(青蔥、韭菜、洋蔥本身除外)
_RECIPES = {
    '高麗菜': ('清炒高麗菜', '大火快炒,加少許水和鹽,炒到剛軟即可。'),
    '大白菜': ('香菇燴白菜', '香菇絲炒香,放入白菜燜軟,加鹽調味。'),
    '小白菜': ('薑絲炒小白菜', '薑絲爆香後大火快炒,加鹽起鍋。'),
    '青江菜': ('香菇青江菜', '青江菜燙熟擺盤,淋上香菇醬油芡汁。'),
    '空心菜': ('薑絲炒空心菜', '先下梗再下葉,大火快炒,加鹽起鍋。'),
    '油菜': ('清炒油菜', '薑絲爆香後快炒,加鹽調味。'),
    '芥藍': ('薑汁炒芥藍', '先燙過去苦味,再用薑汁快炒。'),
    '芹菜': ('芹菜炒豆乾', '豆乾煸香,加芹菜段快炒,醬油調味。'),
    '韭菜': ('清炒韭菜', '切段後大火快炒約 1 分鐘,加鹽起鍋。'),
    '萵苣(A菜)': ('燙A菜', '滾水燙 1 分鐘,淋醬油和香油。'),
    '秋葵': ('涼拌秋葵', '整根燙 2 分鐘後冰鎮,沾醬油食用。'),
    '紅蘿蔔': ('紅蘿蔔炒豆皮', '切絲用油炒軟,加豆皮拌炒調味。'),
    '青蔥': ('蔥油拌麵', '蔥段用小火煸香成蔥油,拌麵加醬油。'),
    '四季豆': ('乾煸四季豆', '煸到表皮微皺,加薑末和醬油拌炒。'),
    '絲瓜': ('薑絲燴絲瓜', '薑絲爆香,絲瓜加少許水燜軟,加鹽。'),
    '小黃瓜': ('涼拌小黃瓜', '拍碎後用鹽抓醃,加醋、糖、香油拌勻。'),
    '大黃瓜': ('大黃瓜香菇湯', '去皮去籽切塊,和香菇煮到透明,加鹽。'),
    '冬瓜': ('薑絲冬瓜湯', '冬瓜切塊,加薑絲煮到透明,加鹽。'),
    '扁蒲': ('香菇燴扁蒲', '切絲和香菇一起燜軟,加鹽和白胡椒。'),
    '番茄': ('番茄豆腐湯', '番茄炒出汁後加水,放入豆腐煮滾調味。'),
    '白蘿蔔': ('白蘿蔔湯', '切塊加薑片小火煮到軟透,加鹽。'),
    '洋蔥': ('涼拌洋蔥', '切絲泡冰水去辛辣,淋和風醬。'),
    '南瓜': ('蒸南瓜', '切塊蒸 15 分鐘到鬆軟,直接吃或壓成泥。'),
    '地瓜': ('烤地瓜', '洗淨不去皮,200 度烤約 50 分鐘。'),
    '玉米': ('水煮玉米', '滾水煮約 10 分鐘,撒少許鹽。'),
    '地瓜葉': ('燙地瓜葉', '滾水燙 1 分鐘,淋醬油和香油。'),
    '莧菜': ('莧菜豆腐羹', '莧菜煮軟,加豆腐丁,勾薄芡調味。'),
    '菠菜': ('涼拌菠菜', '燙熟擠乾,加芝麻、醬油和香油。'),
    '花椰菜': ('清炒花椰菜', '先燙過,再和紅蘿蔔片拌炒調味。'),
    '苦瓜': ('涼拌苦瓜', '去籽切薄片,燙後冰鎮,沾梅子醬。'),
    '甜椒': ('甜椒炒杏鮑菇', '切條和杏鮑菇大火快炒,加鹽和黑胡椒。'),
    '茄子': ('涼拌茄子', '蒸 8 分鐘放涼,淋醬油、醋和香油。'),
    '竹筍': ('涼拌竹筍', '帶殼冷水煮熟後放涼,去殼切塊沾醬。'),
    '馬鈴薯': ('醋溜馬鈴薯絲', '切絲泡水去澱粉,大火快炒,加醋和鹽。'),
    '杏鮑菇': ('香煎杏鮑菇', '切片煎到兩面金黃,撒鹽和黑胡椒。'),
    '香蕉': ('香蕉豆漿', '香蕉和無糖豆漿打勻,當早餐或點心。'),
    '西瓜': ('冰鎮西瓜', '切片直接吃,或打成西瓜汁。'),
    '鳳梨': ('鳳梨切盤', '切塊直接吃,也可打成果汁。'),
    '芒果': ('芒果切盤', '切丁直接吃,或搭配豆花當甜點。'),
    '葡萄': ('新鮮葡萄', '洗淨直接吃,當飯後水果。'),
    '梨': ('梨子切盤', '去皮切片直接吃,當飯後水果。'),
    '芭樂': ('芭樂切盤', '切片直接吃,可撒少許梅粉。'),
    '木瓜': ('木瓜切盤', '去籽切塊直接吃,當飯後水果。'),
}


def fallback_recipes(picks, table):
    """沒有 Gemini 金鑰或呼叫失敗時的備援:每個品項對應一道固定做法(規則式,不是 AI 生成)。"""
    out = []
    for nm in picks:
        t = table[table.common_name == nm].iloc[0]
        name, how = _RECIPES.get(nm, (f'清炒{nm}', '簡單調味快炒。'))
        out.append(f'**{name}**({nm}):{how}(預測批發價約 {t.pred_price7:.0f} 元/公斤)')
    return out
