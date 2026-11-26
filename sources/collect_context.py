from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
OUT = ROOT / 'data/processed'
IDS = [18049, 17714, 21732, 17707, 15830, 28064, 21959, 17242]
NS = {'o': 'http://www.openarchives.org/OAI/2.0/', 'd': 'http://purl.org/dc/elements/1.1/'}
LANG = '{http://www.w3.org/XML/1998/namespace}lang'


def run(refresh=False):
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    mf = RAW / 'context_manifest.json'
    log = json.loads(mf.read_text()) if mf.exists() else []
    ses = requests.Session()
    ses.headers['User-Agent'] = 'CourseworkEducationalStatistics/1.0 (educational data analysis)'

    def get(name, url, par=None):
        fp = RAW / name
        old = next((x for x in reversed(log) if x['file'] == name and x.get('status') == 200), None)
        if not refresh and fp.exists() and old:
            assert hashlib.sha256(fp.read_bytes()).hexdigest() == old['sha256'], name
            return fp.read_bytes(), old['retrieved_at']
        t = perf_counter()
        r = ses.get(url, params=par, timeout=50)
        row = {
            'file': name, 'url': r.url, 'status': r.status_code,
            'retrieved_at': datetime.now(timezone.utc).isoformat(),
            'seconds': round(perf_counter() - t, 4), 'bytes': len(r.content),
            'sha256': hashlib.sha256(r.content).hexdigest(),
            'content_type': r.headers.get('Content-Type', '')
        }
        log.append(row)
        mf.write_text(json.dumps(log, ensure_ascii=False, indent=2))
        r.raise_for_status()
        fp.write_bytes(r.content)
        print(name, row['status'], row['bytes'], flush=True)
        return r.content, row['retrieved_at']

    buf, dt = get('openedu_list.json', 'https://openedu.ru/api/courses/list/', {'page_size': 30})
    js = json.loads(buf)
    cu = pd.DataFrame(js['results'])
    cu = cu.loc[cu['org'].isin(['hse', 'urfu'])].copy()
    assert len(cu) > 0 and not cu.duplicated(['org', 'course_id']).any()
    rows = []
    for x in cu.to_dict('records'):
        url = f"https://openedu.ru/course/{x['org']}/{x['course_id']}/"
        fn = re.sub(r'[^A-Za-z0-9_-]', '_', f"{x['org']}_{x['course_id']}")
        buf, at = get(f'openedu_{fn}.html', url)
        sp = BeautifulSoup(buf, 'html.parser')
        vals = [n.get_text(' ', strip=True) for n in sp.select('div[class*="product-attribute-module"] span')]
        assert vals, f'Не найдены характеристики курса: {url}'
        def one(pattern):
            return next((v for v in vals if re.search(pattern, v, re.I)), None)
        wk, hr, cr, ln = one(r'^\d+\s+нед'), one('час'), one('зач'), one('язык')
        def numbers(v):
            return [float(z.replace(',', '.')) for z in re.findall(r'\d+(?:[.,]\d+)?', v or '')]
        wv, hv, cv = numbers(wk), numbers(hr), numbers(cr)
        dirs = list(dict.fromkeys(n.get_text(' ', strip=True) for n in sp.select('a[href^="/course/?group_id="]')))
        row = {
            'uni': x['org'], 'code': x['course_id'], 'title': x['name'],
            'weeks': wv[0] if wv else None,
            'hours_min': hv[0] if hv else None, 'hours_max': hv[-1] if hv else None,
            'credits': cv[0] if cv else None, 'language': ln,
            'certificate': True if one('сертиф') else None,
            'directions': dirs, 'workload_text': hr,
            'approximate': bool(re.search('около', hr or '', re.I)),
            'retrieved_at': at, 'catalog_retrieved_at': dt, 'url': url
        }
        rows.append(row)
    co = pd.DataFrame(rows)
    assert co['hours_min'].le(co['hours_max']).fillna(True).all()
    co.to_json(OUT / 'courses.json', orient='records', force_ascii=False, indent=2)
    cs = co.copy()
    cs['directions'] = cs['directions'].map(lambda v: json.dumps(v, ensure_ascii=False))
    cs.to_csv(OUT / 'courses.csv', index=False)

    def vals(x, name, lang=None):
        v = x.findall(f'.//d:{name}', NS)
        return [(z.text or '').strip() for z in v if lang is None or z.get(LANG) == lang]

    rows = []
    for aid in IDS:
        par = {'verb': 'GetRecord', 'metadataPrefix': 'oai_dc', 'identifier': f'oai:ojs3.ojs.hse.ru:article/{aid}'}
        buf, at = get(f'oai_{aid}.xml', 'https://vo.hse.ru/en/oai', par)
        x = ET.fromstring(buf)
        assert x.find('o:error', NS) is None, aid
        au = vals(x, 'creator', 'ru')
        kw = vals(x, 'subject', 'ru')
        ttl = vals(x, 'title', 'ru')[0]
        txt = BeautifulSoup(vals(x, 'description', 'ru')[0], 'html.parser').get_text(' ', strip=True)
        txt = re.sub(r'\s+', ' ', txt).strip()
        src = vals(x, 'source', 'ru')[0]
        m = re.search(r';\s*(\d+)\s*[–-]\s*(\d+)\s*$', src)
        np = int(m[2]) - int(m[1]) + 1 if m else None
        yr = re.search(r'\((20\d{2})\)', src)
        row = {
            'id': aid, 'title': ttl, 'authors': au, 'keywords': kw,
            'language': vals(x, 'language'), 'type': vals(x, 'type'),
            'metadata_date': vals(x, 'date')[0], 'issue': src,
            'issue_year': int(yr[1]) if yr else None,
            'authors_count': len(au), 'keywords_count': len(kw), 'pages': np,
            'words': len(re.findall(r'[А-Яа-яЁёA-Za-z]+', txt)), 'chars': len(txt),
            'abstract': txt, 'url': f'https://vo.hse.ru/ru/article/view/{aid}',
            'retrieved_at': at, 'oai_identifier': par['identifier'],
            'identifiers': vals(x, 'identifier'), 'rights': vals(x, 'rights')
        }
        rows.append(row)
    ar = pd.DataFrame(rows)
    assert len(ar) == len(IDS) and ar['id'].is_unique
    assert ar['abstract'].str.len().gt(100).all()
    assert ar['issue_year'].between(2022, 2026).all()
    ar.to_json(OUT / 'articles.json', orient='records', force_ascii=False, indent=2)
    ac = ar.copy()
    for key in ['authors', 'keywords', 'language', 'type', 'identifiers', 'rights']:
        ac[key] = ac[key].map(lambda v: json.dumps(v, ensure_ascii=False))
    ac.to_csv(OUT / 'articles.csv', index=False)
    print(json.dumps({'courses': len(co), 'articles': len(ar), 'catalog_total': js['pagination']['count'], 'missing_courses': co.isna().sum().to_dict(), 'missing_articles': ar.isna().sum().to_dict()}, ensure_ascii=False, indent=2))
    return co, ar


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true')
    arg = ap.parse_args()
    run(arg.refresh)
