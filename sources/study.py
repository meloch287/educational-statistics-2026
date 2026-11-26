from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
import json
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def text_features(articles, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = articles.copy()
    d['text_clean'] = (d['abstract'].fillna('').str.lower().str.replace('ё', 'е', regex=False)
                       .str.replace(r'https?://\S+', ' ', regex=True)
                       .str.replace(r'\s+', ' ', regex=True).str.strip())
    rules = {'отчисление': r'отсев|отчисл|выбыти', 'мотивация': r'мотивац',
             'учебная среда': r'сред[аыуе]|вовлеч|внеучеб|педагогическ|интеграц',
             'благополучие': r'благополуч|депресс|тревож'}
    for k, v in rules.items():
        d[k] = d['text_clean'].str.contains(v).astype(int)
    stop = ('и в во на по для из от до к с со о об а но или как что это этой этого при '
            'также более между среди их его ее не ни у за же бы быть были было является '
            'которые которых который исследования исследование студентов студенты статье данных').split()
    tf = TfidfVectorizer(token_pattern=r'(?u)\b[а-я]{2,}\b', stop_words=stop,
                         ngram_range=(1, 2), max_features=300, sublinear_tf=True)
    mat = tf.fit_transform(d['text_clean'])
    terms = tf.get_feature_names_out()
    vec = pd.DataFrame(mat.toarray(), columns=terms)
    vec.insert(0, 'id', d['id'].to_numpy())
    d['top_terms'] = [', '.join(terms[row.argsort()[::-1][:5]]) for row in mat.toarray()]
    meta = d.drop(columns=['abstract', 'text_clean'])
    sim = cosine_similarity(mat)
    check = sim.copy()
    np.fill_diagonal(check, np.nan)
    i, j = np.unravel_index(np.nanargmax(check), check.shape)
    info = {'articles': len(d), 'features': len(terms),
            'theme_counts': {k: int(d[k].sum()) for k in rules},
            'closest_articles': [int(d.iloc[i]['id']), int(d.iloc[j]['id'])],
            'max_cosine': float(sim[i, j])}
    vec.to_csv(out/'tfidf.csv', index=False)
    meta.to_json(out/'article_metadata.json', orient='records', force_ascii=False, indent=2)
    pd.DataFrame({'term': terms, 'idf': tf.idf_}).to_csv(out/'vocabulary.csv', index=False)
    (out/'text_summary.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(sim, cmap='YlGnBu', vmin=0, vmax=1)
    ax.set_xticks(range(len(d)), d['id'], rotation=45)
    ax.set_yticks(range(len(d)), d['id'])
    for r in range(len(d)):
        for c in range(len(d)):
            ax.text(c, r, f'{sim[r,c]:.2f}', ha='center', va='center',
                    color='white' if sim[r,c]>.7 else 'black', fontsize=8)
    ax.set_title('Сходство аннотаций: TF-IDF и косинусная мера')
    fig.colorbar(im, ax=ax, fraction=.04)
    fig.tight_layout()
    fig.savefig(out/'text_similarity.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    return meta, vec, sim, info


def _flat(frame):
    d = frame.copy()
    for col in d:
        if d[col].map(lambda x: isinstance(x, (list, dict, tuple))).any():
            d[col] = d[col].map(lambda x: json.dumps(x, ensure_ascii=False)
                              if isinstance(x, (list, dict, tuple)) else x)
    return d


def store(sf, y, features, orel, courses, articles, vec, rudn, db_path, vpo=None):
    db = Path(db_path)
    db.parent.mkdir(parents=True, exist_ok=True)
    profile_cols = ['code', 'ac_year', 'semester', 'year_of_study', 'faculty',
                    'funding_type', 'program_level']
    profile = sf[profile_cols].copy()
    outcome = pd.DataFrame({
        'code': sf.code, 'gpa': sf.GPA_previous_sem,
        'debt_before': sf.num_debts_graded_exams_previous_sem + sf['num_debts_pass/fail_exams_previous_sem'],
        'debt_after': sf.num_debts_graded_exams_after_first_retakes_previous_sem + sf['num_debts_pass/fail_exams_after_first_retakes_previous_sem'],
        'unresolved': y,
    })
    x = features.copy()
    x.insert(0, 'code', sf.code)
    tables = {'sfu_features': x, 'orel_performance': orel, 'courses': courses,
              'articles': articles, 'tfidf': vec}
    if vpo is not None:
        tables["vpo_movement"] = vpo
    for key, d in (rudn or {}).items():
        if key in ['programs', 'forms', 'totals', 'wide']:
            tables['rudn_'+key] = d
    with TemporaryDirectory(dir=db.parent) as td:
        fp = Path(td)/db.name
        with closing(sqlite3.connect(fp)) as cn:
            cn.execute('PRAGMA foreign_keys=ON')
            profile.to_sql('sfu_profile', cn, index=False)
            cn.execute('CREATE UNIQUE INDEX profile_code ON sfu_profile(code)')
            cn.execute('CREATE TABLE sfu_outcome(code TEXT PRIMARY KEY REFERENCES sfu_profile(code), gpa REAL CHECK(gpa BETWEEN 0 AND 5), debt_before INTEGER CHECK(debt_before>=1), debt_after INTEGER CHECK(debt_after>=0), unresolved INTEGER CHECK(unresolved IN(0,1)))')
            outcome.to_sql('sfu_outcome', cn, index=False, if_exists='append')
            for key, d in tables.items():
                _flat(d).to_sql(key, cn, index=False)
                if cn.execute(f'SELECT COUNT(*) FROM "{key}"').fetchone()[0] != len(d):
                    raise ValueError(f'Неполная запись таблицы {key}')
            cn.execute('CREATE UNIQUE INDEX features_code ON sfu_features(code)')
            if cn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('Ошибка SQLite')
            if cn.execute('PRAGMA foreign_key_check').fetchall():
                raise ValueError('Нарушены связи таблиц')
            cn.commit()
        fp.replace(db)
    return len(tables)+2
