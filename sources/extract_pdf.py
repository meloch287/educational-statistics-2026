"""Read session results from Appendix 3 of official Orel University PDF reports.

Only published values are extracted. Counts at 31 December are not used as
session denominators. Ambiguous layouts are returned in issues for review.
"""
from pathlib import Path
from collections import Counter
from urllib.parse import unquote
import hashlib
import json
import math
import re

import pdfplumber
from pypdf import PdfReader

YEAR_RE = re.compile(r'(20\d{2})\s*[/\-–]\s*(20\d{2}|\d{2})')
STRUCTURAL_FLAGS = {
    'missing_academic_year', 'invalid_academic_year', 'missing_metric',
    'study_form_not_explicit_near_table', 'study_form_mixed_or_unclear',
    'cohort_year_context_unconfirmed', 'unlabeled_multiple_rows',
    'aggregate_total_excluded', 'course_spans_multiple_academic_years', 'duplicate_metric_period_columns',
}

def clean(s):
    return re.sub(r'\s+', ' ', s or '').strip()

def number(s):
    s = clean(s).replace('%','').replace(',','.').replace(' ','')
    return float(s) if re.fullmatch(r'\d+(?:\.\d+)?',s) else None

def year(s):
    m = YEAR_RE.search(s or '')
    return m[1]+'/'+('20'+m[2] if len(m[2])==2 else m[2]) if m else ''

def session(s):
    s = (s or '').lower()
    return 'winter' if 'зимн' in s else 'summer' if 'летн' in s else ''

def form(s):
    s = clean(s).lower().replace('–','-')
    part = bool(re.search(r'\bочно[ -]заочн(?:ая|ой|ую|ое|ые)\b',s))
    s = re.sub(r'\bочно[ -]заочн(?:ая|ой|ую|ое|ые)\b','',s)
    remote = bool(re.search(r'\bзаочн(?:ая|ой|ую|ое|ые)\b',s))
    full = bool(re.search(r'\bочн(?:ая|ой|ую|ое|ые)\b',s))
    if sum([part,remote,full])>1:
        return 'mixed_or_unclear'
    return 'очно-заочная' if part else 'заочная' if remote else 'очная' if full else ''

def extract_pdf(path, metadata, pages=None):
    file = Path(path)
    url = metadata['source_url']
    key = metadata.get('source_key', file.stem)
    catalog_year = int(metadata.get('catalog_year', 2024))
    pages = pages if pages is not None else metadata.get('pages')
    if pages is None:
        pages = [page.extract_text() or '' for page in PdfReader(file).pages]
    title = metadata.get('program_name') or unquote(url.rsplit('/',1)[-1]).removesuffix('.pdf')
    source_sha256 = hashlib.sha256(file.read_bytes()).hexdigest()
    cm = re.search(r'\b(\d{2})[._](\d{2})[._](\d{2})\b',title)
    code = '.'.join(cm.groups()) if cm else ''
    level = {'03':'Бакалавриат','04':'Магистратура','05':'Специалитет','06':'Аспирантура','08':'Ординатура'}.get(code[3:5],'')
    rows=[];issues=[];tables=[];drop=[];formula=[]
    for pi,text in enumerate(pages):
        for m in re.finditer('отчисл',text,re.I):
            drop.append(dict(source_key=key,source_url=url,source_page=pi+1,program_code=code,program_name=title,snippet=clean(text[max(0,m.start()-180):m.end()+350])))
        if 'Пояснения для расч' in text:
            formula.append(dict(source_key=key,source_url=url,source_page=pi+1,text=clean(text)))
    hit_pages = [pi for pi,t in enumerate(pages) if re.search(r'абсолютн[аяой]+\s+успеваемость',t,re.I) and re.search(r'сессия',t,re.I)]
    current_form = ''
    with pdfplumber.open(file) as pdf:
        for pi in hit_pages:
            page=pdf.pages[pi];last_bottom=0
            for ti,table in enumerate(page.find_tables(),1):
                raw=table.extract();text=clean(' '.join(c or '' for row in raw for c in row)).lower()
                if not ('абсолютн' in text and 'качественн' in text and 'сессия' in text):
                    continue
                preceding=page.crop((0,last_bottom,page.width,table.bbox[1])).extract_text() or ''
                last_bottom=table.bbox[3]
                context=clean(preceding)
                tables.append(dict(source_key=key,source_url=url,source_page=pi+1,source_table=ti,preceding_context=context,rows=raw))
                hi=next((ri for ri,row in enumerate(raw) if sum(bool(session(c)) for c in row)>=2),None)
                if hi is None:
                    issues.append(dict(source_key=key,page=pi+1,table=ti,error='missing_session_header'));continue
                header=[clean(c) for c in raw[hi] if session(c)]
                if len(header)%3 or len(header)<6:
                    issues.append(dict(source_key=key,page=pi+1,table=ti,error='unsupported_session_columns',header=header));continue
                periods=len(header)//3
                periods_info=[(year(c),session(c)) for c in header[:periods]]
                if any([(year(c),session(c)) for c in header[j*periods:(j+1)*periods]]!=periods_info for j in [1,2]):
                    issues.append(dict(source_key=key,page=pi+1,table=ti,error='inconsistent_metric_period_headers',header=header));continue
                context_form = form(context)
                if context_form:
                    current_form = context_form
                previous_form = current_form
                context_group=''
                ay=re.findall(r'(20\d{2})\s*(?:год|г\.?\s*)?\s*(?:набора|н[а.]?)',context,re.I)
                if ay:
                    context_group=ay[-1]+' год набора'
                else:
                    parenth=re.findall(r'\((20\d{2})\)',context)
                    if parenth:
                        context_group='Год в подписи: '+parenth[-1]
                course_match=list(re.finditer(r'\b([1-6])\s*курс',context,re.I))
                if course_match:
                    context_group=course_match[-1][1]+' курс'
                groups = re.findall(r'\bгрупп[аы]?\s+([0-9][\w.-]+)', context, re.I)
                if groups:
                    context_group = ' | '.join(x for x in [context_group, 'группа '+groups[-1]] if x)
                header_course = ''
                if 'курс' in text:
                    hc = [clean(c) for c in raw[hi] if not session(c) and re.fullmatch(r'[1-6]', clean(c))]
                    if len(hc) == 1:
                        header_course = hc[0]
                data_rows=[]
                for ri,row in enumerate(raw[hi+1:],hi+2):
                    compact=[clean(c) for c in row if clean(c)]
                    if not compact:
                        continue
                    if sum(number(c) is not None for c in compact)<2:
                        sf=form(' '.join(compact))
                        if sf:
                            previous_form=sf
                        continue
                    target=3*periods
                    if len(row)==target:
                        values=[clean(c) for c in row];prefix=''
                    elif len(compact)>=target and len(compact)<=target+3:
                        values=compact[-target:];prefix=' | '.join(compact[:-target])
                    elif len(row)==target+1:
                        prefix=clean(row[0]);values=[clean(c) for c in row[1:]]
                    else:
                        issues.append(dict(source_key=key,page=pi+1,table=ti,row=ri,error='unmapped_data_row',raw=row));continue
                    if sum(number(c) is not None for c in values)<2:
                        continue
                    if any(c and number(c) is None and not re.fullmatch(r'[-–—−]+',c) for c in values):
                        issues.append(dict(source_key=key,page=pi+1,table=ti,row=ri,error='nonnumeric_metric_cell',raw=row));continue
                    subgroup=' | '.join(x for x in [context_group,prefix] if x)
                    sf=form(prefix) or previous_form
                    co=re.search(r'\b([1-6])\s*курс',subgroup,re.I)
                    if co:
                        course=co[1]
                    elif 'курс' in text and re.fullmatch('[1-6]',prefix):
                        course=prefix;subgroup=prefix+' курс'
                    else:
                        course=header_course
                    if header_course and not subgroup:
                        subgroup=header_course+' курс'
                    total=bool(re.search(r'итог|всего',prefix,re.I))
                    for j,(academic_year,sess) in enumerate(periods_info):
                        n=number(values[j]);a=number(values[periods+j]);q=number(values[2*periods+j]);flags=[]
                        if not any(v is not None for v in [n,a,q]):continue
                        if periods_info.count((academic_year,sess))>1:flags.append('duplicate_metric_period_columns')
                        if not academic_year:flags.append('missing_academic_year')
                        elif int(academic_year[5:])!=int(academic_year[:4])+1:flags.append('invalid_academic_year')
                        if academic_year and int(academic_year[:4]) not in [catalog_year-1,catalog_year]:flags.append('period_outside_expected_catalog')
                        if academic_year==f'{catalog_year}/{catalog_year+1}' and sess=='summer':flags.append('summer_after_catalog_year')
                        if any(v is None for v in [n,a,q]):flags.append('missing_metric')
                        if n is not None and n!=int(n):flags.append('noninteger_passed_count')
                        if any(v is not None and not 0<=v<=100 for v in [a,q]):flags.append('percentage_out_of_range')
                        if a is not None and q is not None and q>a+0.01:flags.append('quality_gt_absolute')
                        if n is not None and a is not None:
                            if (n==0 and a>0) or (n>0 and a==0):flags.append('count_rate_inconsistent')
                            elif n>0 and 0<a<=100:
                                ar=values[periods+j].replace('%','').replace(',','.').replace(' ','')
                                decimals=len(ar.rsplit('.',1)[1]) if '.' in ar else 0
                                delta=0.5*10**(-decimals)
                                lo=100*n/(a+delta);up=100*n/max(a-delta,1e-9)
                                if math.ceil(lo-1e-8)>math.floor(up+1e-8):flags.append('no_integer_denominator_at_reported_precision')
                        if not sf:flags.append('study_form_not_explicit_near_table')
                        if sf=='mixed_or_unclear':flags.append('study_form_mixed_or_unclear')
                        if context_group.startswith('Год в подписи'):flags.append('cohort_year_context_unconfirmed')
                        if course and len({y for y,_ in periods_info})>1:flags.append('course_spans_multiple_academic_years')
                        if level not in ['Бакалавриат','Магистратура','Специалитет']:flags.append('level_out_of_scope')
                        data_rows.append(dict(university='Орловский государственный университет имени И.С. Тургенева',catalog_year=catalog_year,source_key=key,source_sha256=source_sha256,source_url=url,source_file=str(file),source_page=pi+1,source_table=ti,source_row=ri,source_period_index=j+1,program_code=code,program_name=title,level=level,subgroup_raw=subgroup,study_form=sf,course=course,academic_year=academic_year,session=sess,passed_n=n,absolute_pct=a,quality_pct=q,denominator_n='',is_total=total,passed_n_raw=values[j],absolute_pct_raw=values[periods+j],quality_pct_raw=values[2*periods+j],header_raw=json.dumps([header[j],header[periods+j],header[2*periods+j]],ensure_ascii=False),flags=';'.join(flags),structural_flags=';'.join(f for f in flags if f in STRUCTURAL_FLAGS),raw_row=json.dumps(row,ensure_ascii=False)))
                if any(not r['is_total'] for r in data_rows):
                    for r in data_rows:
                        if r['is_total']:
                            r['flags']+=';aggregate_total_excluded'
                            r['structural_flags']+=';aggregate_total_excluded'
                rows.extend(data_rows)
    counts=Counter((r['academic_year'],r['session'],r['study_form']) for r in rows if not r['subgroup_raw'])
    for r in rows:
        if not r['subgroup_raw'] and counts[(r['academic_year'],r['session'],r['study_form'])]>1:
            r['flags']+=';unlabeled_multiple_rows'
            r['structural_flags']+=';unlabeled_multiple_rows'
    return dict(rows=rows,issues=issues,tables=tables,drop=drop,formula=formula)
