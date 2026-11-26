"""Extract factual OGU performance cells without changing source values."""
import pathlib,json,hashlib,re,zipfile,xml.etree.ElementTree as ET,csv,html,urllib.parse,collections,math
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
def txt(e):return ' '.join(''.join(x.text or '' for x in q.iter(W+'t')) for q in e.findall('.//'+W+'p')).strip() if e.tag==W+'tc' else ''.join(x.text or '' for x in e.iter(W+'t'))
def clean(s):return re.sub(r'\s+',' ',s).strip()
def num(s):
 s=clean(s).replace('%','').replace(',','.').replace(' ','')
 return float(s) if re.fullmatch(r'\d+(?:\.\d+)?',s) else None
def year(s):
 m=re.search(r'(20\d\d)\s*[/\-–]\s*(20\d\d|\d\d)',s)
 return m[1]+'/'+(('20'+m[2]) if len(m[2])==2 else m[2]) if m else ''
def sess(s):
 return 'winter' if 'зим' in s.lower() else 'summer' if 'летн' in s.lower() else ''
def form(s):
 s=s.lower()
 part=bool(re.search(r'\bочно[ -]заочн(?:ая|ой|ую|ое|ые)\b',s))
 s=re.sub(r'\bочно[ -]заочн(?:ая|ой|ую|ое|ые)\b','',s)
 remote=bool(re.search(r'\bзаочн(?:ая|ой|ую|ое|ые)\b',s))
 full=bool(re.search(r'\bочн(?:ая|ой|ую|ое|ые)\b',s))
 if sum([part,remote,full])>1:return 'mixed_or_unclear'
 if part:return 'очно-заочная'
 if remote:return 'заочная'
 if full:return 'очная'
 return ''

def extract_docx(path, metadata):
 f=pathlib.Path(path);key=metadata['source_key'];u=metadata['source_url'];name=metadata['program_name']
 m=re.search(r'\b(\d{2})[._](\d{2})[._](\d{2})\b',name);code='.'.join(m.groups()) if m else ''
 with zipfile.ZipFile(f) as z:xml=ET.fromstring(z.read('word/document.xml'))
 rows=[];issues=[];rawtables=[];dropout_snippets=[];census=[];staff=[];stats=collections.Counter()
 ctx=[];since_table=[];section_form='';in_appendix3=False;ti=0;alltext=clean(txt(xml));stats['parsed_files']+=1
 for match in re.finditer('отчисл',alltext,re.I):dropout_snippets.append({'source_key':key,'source_url':u,'program_name':name,'snippet':alltext[max(0,match.start()-200):match.start()+400]})
 for el in xml.find(W+'body'):
  if el.tag==W+'p':
   paragraph=clean(txt(el));ctx.append(paragraph);since_table.append(paragraph)
   if re.search(r'приложение\s*3\b',paragraph,re.I):in_appendix3=True;section_form=''
   elif re.search(r'приложение\s*[4-9]\b',paragraph,re.I):in_appendix3=False;section_form=''
   continue
  if el.tag!=W+'tbl':continue
  block_context=list(since_table);since_table=[]
  ti+=1;expanded=[];logical=[]
  for tr in el.findall(W+'tr'):
   row=[];lr=[]
   for tc in tr.findall(W+'tc'):
    span=tc.find(W+'tcPr/'+W+'gridSpan');n=int(span.get(W+'val','1')) if span is not None else 1
    row += [clean(txt(tc))]*n;lr.append(clean(txt(tc)))
   expanded.append(row);logical.append(lr)
  st=str(expanded).lower()
  if 'количество обучающихся в текущем учебном году' in st:
   dd=re.search(r'на\s*(\d{2})[. ]+(\d{2})[. ]+(20\d{2})',str(logical))
   census_date='-'.join([dd[3],dd[2],dd[1]]) if dd else ''
   for cri,rr in enumerate(logical,1):
    if len(rr)==4 and num(rr[2]) is not None and form(rr[1]):census.append({'source_key':key,'source_url':u,'source_table':ti,'source_row':cri,'program_code':code,'program_name':name,'census_date':census_date,'study_form':form(rr[1]),'students_n':num(rr[2]),'disabled_students_n':num(rr[3]),'raw_row':json.dumps(rr,ensure_ascii=False)})
  if 'доля научно-педагогических работников' in st:
   for sri,rr in enumerate(logical,1):
    if len(rr)>=4 and num(rr[-1]) is not None and '%' in rr[-2]:staff.append({'source_key':key,'source_url':u,'source_table':ti,'source_row':sri,'program_code':code,'program_name':name,'indicator':rr[1],'value_pct':num(rr[-1])})
  if not ('абсолютн' in st and 'качественн' in st and 'сесс' in st):continue
  stats['performance_tables']+=1;rawtables.append({'source_key':key,'url':u,'table':ti,'preceding_context':ctx[-12:],'rows':expanded})
  header_i=next((i for i,r in enumerate(expanded) if sum(bool(sess(c)) for c in r)>=2),None)
  if header_i is None:issues.append({'key':key,'table':ti,'error':'no_session_header'});continue
  header=expanded[header_i];ncols=len(header);metric={}
  for r in expanded[:header_i]:
   if len(r)!=ncols:continue
   for j,c in enumerate(r):
    if 'абсолютн' in c.lower() and 'успеваем' in c.lower():metric[j]='absolute_pct' if '%' in c else 'passed_n' if 'чел' in c else ''
    elif 'качественн' in c.lower() and 'успеваем' in c.lower():metric[j]='quality_pct'
  if len([m for m in metric.values() if m])<3:
   lh=logical[header_i];prefix_n=next((j for j,c in enumerate(lh) if sess(c)),0)
   groups=[]
   for rr in logical[:header_i]:
    for cc in rr:
     if 'абсолютн' in cc.lower():groups.append('absolute_pct' if '%' in cc else 'passed_n')
     elif 'качественн' in cc.lower():groups.append('quality_pct')
   if groups==['passed_n','absolute_pct','quality_pct'] and (len(lh)-prefix_n)%3==0:
    expanded=logical;header=lh;ncols=len(lh);period_n=(ncols-prefix_n)//3
    metric={j:groups[(j-prefix_n)//period_n] for j in range(prefix_n,ncols)}
  if len([m for m in metric.values() if m])<3:
   issues.append({'key':key,'table':ti,'error':'unmapped_metrics','rows':expanded});continue
  validcols=[j for j in range(ncols) if metric.get(j) and sess(header[j])]
  pre=' '.join(block_context[-12:]);priorform=next((form(c) for c in reversed(block_context[-12:]) if form(c)), '') or section_form
  if priorform:section_form=priorform
  context_group='';context_flags=[]
  for line in reversed(block_context):
   parts=[]
   gm=re.search(r'\bгрупп[аы]\s+([0-9][0-9A-Za-zА-Яа-яЁё/\-]*)',line,re.I)
   cm=re.search(r'\b([1-6])\s*курс\b',line,re.I)
   ym=re.search(r'\b(20\d{2})\s*(?:год[а]?\s*)?(?:набора|г\.?н\.?)',line,re.I)
   pm=re.search(r'\((20\d{2})\)',line)
   if gm:parts.append('группа '+gm[1])
   if cm:parts.append(cm[1]+' курс')
   if ym:parts.append(ym[1]+' год набора')
   elif pm:parts.append('Год в подписи: '+pm[1]);context_flags.append('cohort_year_context_unconfirmed')
   if parts:context_group=' | '.join(parts);break
  candidates=[]
  for ri,r in enumerate(expanded[header_i+1:],header_i+2):
   if not any(num(c) is not None for c in r):
    sectionform=form(' '.join(r))
    if sectionform:priorform=sectionform
   if len(r)!=ncols:
    if len(r)<ncols and not any(num(c) is not None for c in r):continue
    issues.append({'key':key,'table':ti,'row':ri,'error':'column_count','expected':ncols,'raw_row':r});continue
   if not any(num(r[j]) is not None for j in validcols):continue
   prefix=' | '.join(c for j,c in enumerate(r) if j not in validcols and c)
   prefix=' | '.join(c for c in [context_group,prefix] if c)
   parsed_r=list(r)
   for j in validcols:
    if metric.get(j)=='passed_n' and num(r[j]) is None and re.search(r'форма|курс|выпуск|очная|заочная',r[j],re.I):
     front=re.match(r'^(\d+)\s*\(([1-6])\s*курс\)\s*$',r[j],re.I)
     if front:
      prefix=(prefix+' | '+front[2]+' курс').strip(' |');parsed_r[j]=front[1];continue
     pm=re.match(r'^(.*?)\s+(\d+(?:[,.]\d+)?)\s*$',r[j])
     if pm:
      prefix=(prefix+' | '+pm[1]).strip(' |');parsed_r[j]=pm[2]
   is_total=bool(re.search(r'итог|всего',prefix,re.I))
   sessions=[]
   for j in validcols:
    pair=(year(header[j]),sess(header[j]))
    if pair not in sessions:sessions.append(pair)
   for ay,se in sessions:
    vals={};rawvals={};flags=list(context_flags);assigned_metrics=set()
    for j in validcols:
     if (year(header[j]),sess(header[j]))==(ay,se):
      mm=metric[j]
      if mm in assigned_metrics:
       if 'duplicate_metric_period_columns' not in flags:flags.append('duplicate_metric_period_columns')
       if vals.get(mm) is not None:continue
      vals[mm]=num(parsed_r[j]);rawvals[mm]=r[j];assigned_metrics.add(mm)
    if not any(v is not None for v in vals.values()):continue
    if not ay:flags.append('missing_academic_year')
    elif int(ay[5:])!=int(ay[:4])+1:flags.append('invalid_academic_year')
    a,q,n=vals.get('absolute_pct'),vals.get('quality_pct'),vals.get('passed_n')
    if a is not None and q is not None and q>a+0.01:flags.append('quality_gt_absolute')
    if any(v is not None and not 0<=v<=100 for v in [a,q]):flags.append('percentage_out_of_range')
    if n is not None and n!=int(n):flags.append('noninteger_passed_count')
    if n is not None and a is not None:
     if (n==0 and a>0) or (n>0 and a==0):flags.append('count_rate_inconsistent')
     elif n>0 and 0<a<=100:
      ar=rawvals.get('absolute_pct','').replace('%','').strip().replace(',','.')
      precision=len(ar.rsplit('.',1)[1]) if '.' in ar else 0
      delta=0.5*(10**(-precision))
      lower=100*n/(a+delta);upper=100*n/max(a-delta,1e-9)
      if math.ceil(lower-1e-8)>math.floor(upper+1e-8):flags.append('no_integer_denominator_at_reported_precision')
    if any(v is None for v in [n,a,q]):flags.append('missing_metric')
    if ay and (int(ay[:4])<2024 or int(ay[:4])>2025):flags.append('period_outside_expected_catalog')
    if ay=='2025/2026' and se=='summer':flags.append('summer_2026_in_2025_catalog')
    co=re.search(r'(\d+)\s*курс',prefix,re.I);co=co[1] if co else ''
    if co and len({year(h) for h in header if year(h)})>1:flags.append('course_spans_multiple_academic_years')
    sf=form(prefix) or priorform
    if not sf:flags.append('study_form_not_explicit_near_table')

    candidates.append({'university':'Орловский государственный университет имени И.С. Тургенева','catalog_year':metadata.get('catalog_year',2025),'source_key':key,'source_url':u,'source_file':str(f),'source_page':'','source_table':ti,'source_row':ri,'source_period_index':sessions.index((ay,se))+1,'program_code':code,'program_name':name,'subgroup_raw':prefix,'study_form':sf,'course':co,'academic_year':ay,'session':se,'passed_n':n,'absolute_pct':a,'quality_pct':q,'denominator_n':'','is_total':is_total,'flags':';'.join(flags),'raw_row':json.dumps(r,ensure_ascii=False),'passed_n_raw':rawvals.get('passed_n',''),'absolute_pct_raw':rawvals.get('absolute_pct',''),'quality_pct_raw':rawvals.get('quality_pct',''),'header_raw':json.dumps(header,ensure_ascii=False),'structural_flags':';'.join(f for f in flags if f in ['duplicate_metric_period_columns','cohort_year_context_unconfirmed','course_spans_multiple_academic_years']),'source_sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
  subgroup_counts=collections.Counter((x['academic_year'],x['session'],x['study_form']) for x in candidates if not x['subgroup_raw'])
  for x in candidates:
   if not x['subgroup_raw'] and subgroup_counts[(x['academic_year'],x['session'],x['study_form'])]>1:x['flags']+=';unlabeled_multiple_rows'
  if any(not x['is_total'] for x in candidates):
   for x in candidates:
    if x['is_total']:x['flags']+=';aggregate_total_excluded'
  rows.extend(candidates)
 return {'rows':rows,'issues':issues,'tables':rawtables,'drop':dropout_snippets,'census':census,'staff':staff}
