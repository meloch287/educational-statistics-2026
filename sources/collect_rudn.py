from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from hashlib import sha256
from html.parser import HTMLParser
from urllib.parse import urljoin
import csv
import io
import json
import re
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'processed'

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.extend(v for k, v in attrs if k == 'href' and re.search(r'/file/\d+/data_\d{8}_structure_\d{8}\.csv$', v))

def clean(v):
    return re.sub(r'\s+', ' ', v).strip()

def number(v):
    v = re.sub(r'\s+', '', v).replace(',', '.')
    if not v or v in ['-', '—', 'н/д']:
        return None
    x = float(v)
    if x < 0 or x != int(x):
        raise ValueError(v)
    return int(x)

def level(v):
    s = v.lower()
    for a,b in [('бакалавр','Бакалавриат'),('специалитет','Специалитет'),('магистрат','Магистратура'),('аспирант','Аспирантура'),('ординат','Ординатура')]:
        if a in s:
            return b
    raise ValueError(v)

def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def collect(refresh=False):
    RAW.mkdir(parents=True, exist_ok=True);OUT.mkdir(parents=True, exist_ok=True)
    manifest=[];programs=[];forms=[];totals=[];wide=[]
    mp=OUT/'rudn_manifest.json'
    prior={r['url']:r for r in json.loads(mp.read_text())} if mp.exists() else {}
    ss=requests.Session()
    ss.mount("https://",HTTPAdapter(max_retries=Retry(total=3,connect=3,read=3,backoff_factor=0.5,status_forcelist=[429,500,502,503,504])))
    def get(url, fn):
        fp=RAW/fn;t=perf_counter()
        if fp.exists() and not refresh:
            raw=fp.read_bytes();cached=True
        else:
            r=ss.get(url, timeout=(15,60));r.raise_for_status();raw=r.content;fp.write_bytes(raw);cached=False
        elapsed=perf_counter()-t
        old=prior.get(url,{})
        net=old.get('network_seconds',old.get('seconds') if not old.get('from_local_snapshot',True) else None) if cached else elapsed
        manifest.append({'network_seconds':net,'read_seconds':elapsed if cached else None,'url':url,'file':'data/raw/'+fn,'retrieved_at':datetime.fromtimestamp(fp.stat().st_mtime,timezone.utc).isoformat(),'accessed_at':datetime.now(timezone.utc).isoformat(),'bytes':len(raw),'sha256':sha256(raw).hexdigest(),'seconds':perf_counter()-t,'from_local_snapshot':cached})
        prior[url]=manifest[-1]
        mp.write_text(json.dumps(list(prior.values()),ensure_ascii=False,indent=2))
        return raw
    for kind in ['programs','level']:
        url='https://opendata.rudn.ru/od/'+kind
        page=get(url,'rudn_'+kind+'.html').decode('utf-8')
        p=Links();p.feed(page)
        links=list(dict.fromkeys(p.links))
        if not links:raise ValueError('No CSV links: '+kind)
        for href in links:
            ds=re.search(r'data_(\d{8})_',href)[1]
            date=datetime.strptime(ds,'%d%m%Y').date().isoformat()
            if not refresh and not '2025-06-01' <= date <= '2026-12-01':
                continue
            u=urljoin(url,href)
            raw=get(u,'rudn_'+kind+'_'+date+'.csv')
            rows=list(csv.DictReader(io.StringIO(raw.decode('cp1251')),delimiter=';'))
            for row in rows:
                keys=list(row);lvl=level(row[keys[0]])
                if kind=='programs':
                    name=clean(row[keys[1]]);code=clean(row[keys[2]])
                    vals=[number(row[k]) for k in keys if 'курс' in k]
                    d={'uni':'РУДН','snap':date,'lvl':lvl,'code':code,'name':name}
                    base=d.copy()
                    for k,v in zip([k for k in keys if 'курс' in k],vals):
                        yr=int(re.search(r'^\d+',k)[0])
                        programs.append(dict(base,year=yr,count=v,source_url=u))
                        d['course_'+str(yr)]=v
                    d['total_known']=sum(v for v in vals if v is not None)
                    d['source_url']=u;wide.append(d)
                else:
                    total=next(k for k in keys if 'всего' in k)
                    totals.append({'uni':'РУДН','snap':date,'lvl':lvl,'reported':number(row[total]),'source_url':u})
                    for k in keys:
                        if 'форма' not in k:continue
                        fm='Очно-заочная' if 'очно-заочная' in k else 'Заочная' if 'заочная' in k else 'Очная'
                        forms.append({'uni':'РУДН','snap':date,'lvl':lvl,'form':fm,'count':number(row[k]),'source_url':u})
    assert len({(r['snap'],r['lvl'],r['code'],r['name'],r['year']) for r in programs})==len(programs)
    assert len({(r['snap'],r['lvl'],r['form']) for r in forms})==len(forms)
    write('rudn_programs.csv',programs);write('rudn_forms.csv',forms);write('rudn_totals.csv',totals)
    fields=['uni','snap','lvl','code','name']+['course_'+str(i) for i in range(1,7)]+['total_known','source_url']
    with (OUT/'rudn_wide.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(wide)
    (OUT/'rudn_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('RUDN:',len(programs),'program-course rows,',len(forms),'forms,',len(totals),'level snapshots')
    print('Date range:',min(x['snap'] for x in programs),max(x['snap'] for x in programs))
    return programs,forms,totals

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');a=p.parse_args()
    collect(a.refresh)
