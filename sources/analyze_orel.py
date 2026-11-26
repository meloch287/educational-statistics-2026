"""Reproducible descriptive analysis of aggregated OGU program reports."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from collect_orel import default_reference_dir,load_verified,sha256,verify_reference,write_csv

REASONS={
 'missing_metric':'Отсутствует хотя бы одна из трёх метрик',
 'invalid_metric':'Нечисловое значение метрики',
 'invalid_academic_year':'Учебный год отсутствует или его части непоследовательны',
 'invalid_session':'Не определён сезон сессии',
 'catalog_period_mismatch':'Год таблицы выходит за ожидаемое окно годового отчёта',
 'summer_after_catalog_year':'Летняя сессия относится к году после отчётного',
 'level_out_of_scope':'Не определён бакалавриат, специалитет или магистратура',
 'quality_gt_absolute':'Опубликованная КУ выше АУ при общем знаменателе',
 'percentage_out_of_range':'Процент за пределами 0-100',
 'invalid_passed_count':'Числитель отрицательный или нецелый',
 'count_rate_inconsistent':'Нулевой числитель несовместим с ненулевой АУ или наоборот',
 'duplicate_metric_period_columns':'В таблице несколько колонок одной метрики имеют одинаковый период',
 'unlabeled_multiple_rows':'В одном файле несколько неподписанных строк одной формы за один период',
 'aggregate_total_with_subgroups':'Итог повторяет более подробные строки той же таблицы',
 'exact_duplicate':'Совпадающая запись той же программы, подгруппы, формы и периода',
 'conflicting_unit_period':'Несогласующиеся значения той же программы, подгруппы, формы и периода',
 'unknown_study_form':'Форма непосредственно у таблицы не указана однозначно',
 'unknown_course':'Курс явно не указан',
 'course_spans_multiple_academic_years':'Подпись курса относится к таблице с несколькими учебными годами',
 'cohort_year_context_unconfirmed':'Год в подписи не объявлен годом набора',
 'no_integer_denominator_under_rounding':'Нет целого знаменателя при гипотезе обычного округления АУ',
 'no_joint_integer_counts_under_rounding':'Числитель, АУ и КУ совместно несовместимы с целыми счётчиками при обычном округлении',
 'possible_shared_profile_aggregate':'Полные числовые наборы совпадают у разных профилей одного направления',
}
PRIMARY_EXCLUSIONS={k for k in REASONS if k not in ['unknown_study_form','unknown_course','cohort_year_context_unconfirmed','course_spans_multiple_academic_years','no_integer_denominator_under_rounding','no_joint_integer_counts_under_rounding','possible_shared_profile_aggregate']}
METRICS={'absolute_pct':'Абсолютная успеваемость','quality_pct':'Качественная успеваемость'}
LEVELS=['Бакалавриат','Специалитет','Магистратура']


def clean(value):return re.sub(r'\s+',' ',str(value or '')).strip()
def number(value):
    raw=clean(value)
    annotated=re.fullmatch(r'(\d+)\s*\([1-6]\s*курс\)',raw,re.I)
    if annotated:return float(annotated[1])
    annotated=re.fullmatch(r'(.*?)\s+(\d+(?:[,.]\d+)?)',raw,re.I)
    if annotated and re.search(r'форма|курс|выпуск|очная|заочная',annotated[1],re.I):return float(annotated[2].replace(',','.'))
    s=raw.replace('%','').replace(',','.').replace(' ','')
    if not s or s in ['-','–','—','−','unknown']:return None
    return float(s) if re.fullmatch(r'-?\d+(?:\.\d+)?',s) else None

def norm_text(value):
    return re.sub(r'[^a-zа-я0-9]+',' ',clean(value).lower().replace('ё','е')).strip()

def identity(code,name):
    profile=re.search(r'(?:направленность\s*\(профил[ьи][^)]*\)|профиль|специализация)\s*:\s*(.*)',name,re.I)
    label=profile[1].strip(' ().') if profile else re.sub(r'^\d{2}\.\d{2}\.\d{2}\s*','',name)
    return hashlib.sha256((code+'|'+norm_text(label)).encode()).hexdigest()[:16],label

def rounding_delta(raw):
    s=clean(raw).replace('%','').replace(',','.').replace(' ','')
    places=len(s.rsplit('.',1)[1]) if '.' in s else 0
    return 0.5*10**(-places)


def integer_sensitivity(n,a,q,ar,qr):
    """Feasibility test only. Never return an inferred denominator as observed data."""
    if n is None or n<=0 or a is None or not 0<a<=100 or q is None:return []
    da=rounding_delta(ar);dq=rounding_delta(qr)
    lower=max(int(n),math.ceil(100*n/(a+da)-1e-9))
    upper=math.floor(100*n/max(a-da,1e-9)+1e-9)
    if lower>upper:return ['no_integer_denominator_under_rounding','no_joint_integer_counts_under_rounding']
    if upper-lower>100000:return []  # No claim of infeasibility for an impractically broad interval.
    for total in range(lower,upper+1):
        low=max(0,math.ceil((q-dq)*total/100-1e-9))
        high=min(int(n),math.floor((q+dq)*total/100+1e-9))
        if low<=high:return []
    return ['no_joint_integer_counts_under_rounding']


def _add(row,flag):
    if flag and flag not in row['_flags']:row['_flags'].append(flag)


def normalize_records(raw_records):
    rows=[]
    for raw in raw_records:
        r=dict(raw);r['_flags']=[]
        code=clean(raw.get('program_code_raw')).replace('_','.')
        name=clean(raw.get('program_name_raw'));pid,profile=identity(code,name)
        r.update(program_code=code,program_name=name,profile_name=profile,program_id=pid,
                 subgroup=clean(raw.get('subgroup_raw')) or 'unknown',course=clean(raw.get('course_raw')) or 'unknown',
                 study_form=clean(raw.get('study_form_raw')) or 'unknown',academic_year=clean(raw.get('academic_year_raw')),session=clean(raw.get('session_raw')),
                 level={'03':'Бакалавриат','04':'Магистратура','05':'Специалитет'}.get(code[3:5],'unknown'))
        if r['study_form'] not in ['очная','заочная','очно-заочная']:r['study_form']='unknown'
        if r['course'] not in [str(i) for i in range(1,7)]:r['course']='unknown'
        if r['study_form']=='unknown':_add(r,'unknown_study_form')
        if r['course']=='unknown':_add(r,'unknown_course')
        for flag in clean(raw.get('structural_flags')).split(';'):
            if flag in ['duplicate_metric_period_columns','cohort_year_context_unconfirmed','course_spans_multiple_academic_years']:_add(r,flag)
        if 'course_spans_multiple_academic_years' in r['_flags']:r['course']='unknown';_add(r,'unknown_course')
        for field in ['passed_n','absolute_pct','quality_pct','denominator_n']:
            r[field]=number(raw.get(field+'_raw'))
        n,a,q=r['passed_n'],r['absolute_pct'],r['quality_pct']
        if any(x is None for x in [n,a,q]):_add(r,'missing_metric')
        if n is not None and (n<0 or n!=int(n)):_add(r,'invalid_passed_count')
        if any(x is not None and not 0<=x<=100 for x in [a,q]):_add(r,'percentage_out_of_range')
        if a is not None and q is not None and q>a+1e-9:_add(r,'quality_gt_absolute')
        if n is not None and a is not None and ((n==0 and a>0) or (n>0 and a==0)):_add(r,'count_rate_inconsistent')
        ay=re.fullmatch(r'(20\d{2})/(20\d{2})',r['academic_year'])
        if not ay or int(ay[2])!=int(ay[1])+1:_add(r,'invalid_academic_year')
        else:
            catalog=int(raw.get('catalog_year') or 0)
            if int(ay[1]) not in [catalog-1,catalog]:_add(r,'catalog_period_mismatch')
            if r['session']=='summer' and int(ay[2])>catalog:_add(r,'summer_after_catalog_year')
        if r['session'] not in ['winter','summer']:_add(r,'invalid_session')
        if r['level']=='unknown':_add(r,'level_out_of_scope')
        for flag in integer_sensitivity(n,a,q,raw.get('absolute_pct_raw',''),raw.get('quality_pct_raw','')):_add(r,flag)
        r['is_total']=str(raw.get('is_total_raw','')).lower()=='true' or bool(re.search(r'итог|всего',r['subgroup'],re.I))
        r['unit_id']='|'.join([pid,norm_text(r['subgroup']),r['study_form'],r['course']])
        r['shared_vector_group']=''
        rows.append(r)
    # Ambiguous rows within one source are not made into invented cohorts.
    unlabeled=defaultdict(list);table_groups=defaultdict(list)
    for r in rows:
        if r['subgroup']=='unknown':unlabeled[(r['source_key'],r['program_id'],r['study_form'],r['academic_year'],r['session'])].append(r)
        table_groups[(r['source_key'],r['source_page'],r['source_table'],r['academic_year'],r['session'])].append(r)
    for group in unlabeled.values():
        if len({(r['source_page'],r['source_table'],r['source_row']) for r in group})>1:
            for r in group:_add(r,'unlabeled_multiple_rows')
    for group in table_groups.values():
        if any(not r['is_total'] for r in group):
            for r in group:
                if r['is_total']:_add(r,'aggregate_total_with_subgroups')
    # Deduplication is across sources, retaining all original rows and their provenance.
    repeats=defaultdict(list)
    for r in rows:
        if not (set(r['_flags']) & PRIMARY_EXCLUSIONS):
            repeats[(r['unit_id'],r['academic_year'],r['session'])].append(r)
    for group in repeats.values():
        if len(group)<2:continue
        values={tuple(r[k] for k in ['passed_n','absolute_pct','quality_pct']) for r in group}
        if len(values)>1:
            for r in group:_add(r,'conflicting_unit_period')
        else:
            group.sort(key=lambda r:(-int(r['catalog_year']),0 if r['source_format']=='docx' else 1,r['source_key'],r['record_id']))
            for r in group[1:]:_add(r,'exact_duplicate')
    # A full repeated vector is evidence for an audit, not proof of identical students.
    source_groups=defaultdict(list)
    for r in rows:
        if not (set(r['_flags']) & PRIMARY_EXCLUSIONS):source_groups[(r['source_key'],r['program_id'])].append(r)
    vectors=defaultdict(list)
    for (source,pid),group in source_groups.items():
        if len(group)<2 or len({r['session'] for r in group})<2:continue
        vector=tuple(sorted((r['academic_year'],r['session'],r['study_form'],norm_text(r['subgroup']),r['passed_n'],r['absolute_pct'],r['quality_pct']) for r in group))
        vectors[(group[0]['program_code'],vector)].append(group)
    for (code,vector),groups in vectors.items():
        if len({g[0]['program_id'] for g in groups})<2:continue
        collision=hashlib.sha256((code+repr(vector)).encode()).hexdigest()[:12]
        for group in groups:
            for r in group:
                r['shared_vector_group']=collision;_add(r,'possible_shared_profile_aggregate')
    for r in rows:
        excludes=sorted(set(r['_flags']) & PRIMARY_EXCLUSIONS)
        r['exclusion_reasons']=';'.join(excludes)
        r['warning_flags']=';'.join(sorted(set(r['_flags'])-PRIMARY_EXCLUSIONS))
        r['included_primary']=not excludes
        r['included_rounding_sensitivity']=not excludes and not any(x in r['_flags'] for x in ['no_integer_denominator_under_rounding','no_joint_integer_counts_under_rounding'])
        r['included_independence_sample']=not excludes and not r['shared_vector_group']
        r['exclusion_text']=' | '.join(REASONS[x] for x in excludes)
        del r['_flags']
    return rows


def make_pairs(rows, sensitivity='primary'):
    flag={'primary':'included_independence_sample','rounding':'included_rounding_sensitivity','inclusive':'included_primary'}[sensitivity]
    groups=defaultdict(list)
    for r in rows:
        if r[flag] and (sensitivity!='rounding' or not r['shared_vector_group']):
            # Within the same original file, never a synthetic cross-file pair.
            groups[(r['source_key'],r['unit_id'],r['academic_year'])].append(r)
    pairs=[]
    for (_,unit,year),group in groups.items():
        winter=[r for r in group if r['session']=='winter'];summer=[r for r in group if r['session']=='summer']
        if len(winter)!=1 or len(summer)!=1:continue
        w,s=winter[0],summer[0]
        result={k:w[k] for k in ['program_id','program_code','program_name','profile_name','level','subgroup','study_form','course','source_key','source_url','source_sha256']}
        result.update(unit_id=unit,academic_year=year,winter_record_id=w['record_id'],summer_record_id=s['record_id'])
        for metric in METRICS:
            result[metric+'_winter']=w[metric];result[metric+'_summer']=s[metric];result[metric+'_change_pp']=s[metric]-w[metric]
        result['passed_n_winter']=w['passed_n'];result['passed_n_summer']=s['passed_n']
        pairs.append(result)
    return pairs


def bootstrap_mean(values,rng,n_boot):
    a=np.asarray(values,dtype=float)
    if not len(a):return None,None,None
    if len(a)==1:return float(a[0]),None,None
    means=np.mean(rng.choice(a,size=(n_boot,len(a)),replace=True),axis=1)
    lo,hi=np.quantile(means,[.025,.975])
    return float(np.mean(a)),float(lo),float(hi)


def summarize_pairs(pairs,seed=20261130,n_boot=4000):
    rng=np.random.default_rng(seed);out=[]
    for year in sorted({p['academic_year'] for p in pairs}):
        selected=[p for p in pairs if p['academic_year']==year]
        for metric in METRICS:
            by_program=defaultdict(list)
            for row in selected:by_program[row['program_id']].append(row[metric+'_change_pp'])
            values=[float(np.mean(v)) for _,v in sorted(by_program.items())]
            mean,lo,hi=bootstrap_mean(values,rng,n_boot)
            out.append(dict(academic_year=year,metric=metric,n_pairs=len(selected),n_programs=len(values),mean_change_pp=mean,ci_low_pp=lo,ci_high_pp=hi,estimand='Среднее по программам изменение; внутри программы равный вес явно указанных подгрупп',bootstrap='Программы, 95% percentile CI',seed=seed,n_boot=n_boot))
    return out


def descriptive_summary(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['included_primary']:groups[(r['academic_year'],r['level'],r['session'])].append(r)
    out=[]
    for (year,level,season),group in sorted(groups.items()):
        for metric in METRICS:
            a=np.asarray([r[metric] for r in group])
            out.append(dict(academic_year=year,level=level,session=season,metric=metric,n_records=len(group),n_programs=len({r['program_id'] for r in group}),mean_pct=float(np.mean(a)),median_pct=float(np.median(a)),p25_pct=float(np.quantile(a,.25)),p75_pct=float(np.quantile(a,.75)),weighting='Равный вес опубликованных агрегированных строк; это не доля студентов университета'))
    return out


def program_comparison(rows,period='2024/2025',season='summer',rounding=False):
    groups=defaultdict(list);selected=[];selection_audit=[]
    for r in rows:
        if r['included_independence_sample'] and (not rounding or r['included_rounding_sensitivity']) and r['academic_year']==period and r['session']==season:
            groups[r['program_id']].append(r)
    for pid,group in sorted(groups.items()):
        # Only a directly reported whole-program/form aggregate. No weighted average
        # is invented from percentages without session denominators.
        eligible=[r for r in group if r['course']=='unknown' and (r['subgroup']=='unknown' or re.fullmatch(r'(?:очная|заочная|очно-заочная)(?: форма(?: обучения)?)?',r['subgroup'].lower()))]
        full=[r for r in eligible if r['study_form']=='очная']
        if len(full)==1:chosen=full[0];why='Единственный явный агрегат очной формы'
        elif len(eligible)==1:chosen=eligible[0];why='Единственный опубликованный агрегат программы/формы'
        else:
            selection_audit.append(dict(program_id=pid,program_name=group[0]['program_name'],included=False,reason='Нет единственного сопоставимого агрегата программы/формы; подгруппы без знаменателей не усредняются',n_candidates=len(group)))
            continue
        chosen=dict(chosen);chosen['selection_rule']=why;selected.append(chosen)
        selection_audit.append(dict(program_id=pid,program_name=chosen['program_name'],included=True,reason=why,n_candidates=len(group)))
    assert len({r['program_id'] for r in selected})==len(selected)
    return selected,selection_audit


def level_summary(selected,seed=20261130,n_boot=4000):
    rng=np.random.default_rng(seed);out=[]
    for level in LEVELS:
        group=[r for r in selected if r['level']==level]
        if not group:continue
        for metric in METRICS:
            mean,lo,hi=bootstrap_mean([r[metric] for r in group],rng,n_boot)
            out.append(dict(level=level,metric=metric,n_programs=len(group),mean_pct=mean,ci_low_pct=lo,ci_high_pct=hi,median_pct=float(np.median([r[metric] for r in group])),known_full_time_programs=sum(r['study_form']=='очная' for r in group),weighting='Один прямой агрегат на программу; программы имеют равный вес'))
    return out


def plots(output,levels,paired,case,period,season):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10,'savefig.dpi':170})
    colors={'absolute_pct':'#22577A','quality_pct':'#C56E33'}
    fig,ax=plt.subplots(figsize=(9,5.2))
    present=[level for level in LEVELS if any(r['level']==level for r in levels)]
    for mi,metric in enumerate(METRICS):
        for li,level in enumerate(present):
            rows=[r for r in levels if r['metric']==metric and r['level']==level]
            if not rows:continue
            r=rows[0];x=li+(-.12 if mi==0 else .12)
            lo=r['ci_low_pct'];hi=r['ci_high_pct'];err=None if lo is None else [[r['mean_pct']-lo],[hi-r['mean_pct']]]
            ax.errorbar(x,r['mean_pct'],yerr=err,fmt='o',capsize=4,color=colors[metric],label=METRICS[metric] if li==0 else None)
    ax.set_xticks(range(len(present)),[f"{l}\n(n={next(r['n_programs'] for r in levels if r['level']==l)})" for l in present]);ax.set_ylim(0,105);ax.set_ylabel('Средняя доля по программам, %');ax.grid(axis='y',alpha=.2);ax.legend(loc='lower left')
    season_ru='летняя' if season=='summer' else 'зимняя'
    ax.set_title(f'ОГУ: {season_ru} сессия {period}\nОдна строка на программу, 95% bootstrap-интервалы',loc='left',pad=16)
    fig.text(.12,.02,'Равный вес программ. Различия описательные; неизвестные формы обучения сохранены.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(output/'01_levels_fixed_period.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.2));years=sorted({r['academic_year'] for r in paired})
    for mi,metric in enumerate(METRICS):
        for yi,year in enumerate(years):
            row=next(r for r in paired if r['academic_year']==year and r['metric']==metric);y=yi+(-.13 if mi==0 else .13)
            lo=row['ci_low_pp'];hi=row['ci_high_pp'];err=None if lo is None else [[row['mean_change_pp']-lo],[hi-row['mean_change_pp']]]
            ax.errorbar(row['mean_change_pp'],y,xerr=err,fmt='o',capsize=4,color=colors[metric],label=METRICS[metric] if yi==0 else None)
    ax.axvline(0,color='#777777',linewidth=1);ax.set_yticks(range(len(years)),[f"{y}\n(n={next(r['n_programs'] for r in paired if r['academic_year']==y)})" for y in years]);ax.set_xlabel('Летняя минус зимняя сессия, процентные пункты');ax.grid(axis='x',alpha=.2);ax.legend()
    ax.set_title('Парные изменения внутри одной программы и подгруппы\nПары только внутри исходного файла, bootstrap по программам',loc='left',pad=16)
    fig.text(.12,.02,'Показаны 95% интервалы среднего изменения. Изменение состава студентов не контролируется.',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1));fig.savefig(output/'02_paired_changes.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,5))
    xs=np.arange(2);total=[case['winter']['denominator_n'],case['summer']['denominator_n']];passed=[case['winter']['passed_n'],case['summer']['passed_n']]
    axes[0].bar(xs,total,color='#CDD6DD',label='Контингент');axes[0].bar(xs,passed,color='#22577A',label='Положительно аттестованы')
    for x,t,n in zip(xs,total,passed):axes[0].text(x,t+.35,str(t),ha='center');axes[0].text(x,n/2,str(n),ha='center',color='white',weight='bold')
    axes[0].set_xticks(xs,['Зима 2025','Лето 2025']);axes[0].set_ylim(0,20);axes[0].set_yticks([0,5,10,15,20]);axes[0].set_ylabel('Человек');axes[0].legend(loc='upper right');axes[0].set_title('12 успешно аттестованных в обе сессии',loc='left')
    reported=[case['winter']['absolute_pct_reported'],case['summer']['absolute_pct_reported']]
    axes[1].bar(xs,reported,color=['#9BB6C7','#22577A'])
    for x,value in zip(xs,reported):axes[1].text(x,value+2,str(value).replace('.',',').removesuffix(',0')+'%',ha='center')
    axes[1].set_xticks(xs,['Зима 2025','Лето 2025']);axes[1].set_ylim(0,112);axes[1].set_ylabel('Опубликованные АУ и КУ, %');axes[1].set_title('Пять отчисленных:\nзнаменатель снизился с 17 до 12',loc='left')
    fig.suptitle('ОГУ: Дошкольное образование и Дополнительное образование',x=.08,ha='left',fontsize=13)
    fig.text(.08,.02,'Источник: примечание к приложению 3. Отчисления 14.05.2025, приказ №11321.\nВ отчёте 70,5%; по явным счётчикам 12/17 = 70,59%. Исходное значение не исправлено.',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94));fig.savefig(output/'03_dropout_denominator_case.png');plt.close(fig)


def run_analysis(reference_dir=None,output_dir='orel_results',period='2024/2025',session='summer',seed=20261130,n_boot=4000):
    reference=Path(reference_dir or default_reference_dir());manifest=verify_reference(reference);raw=load_verified(reference)
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    rows=normalize_records(raw);descriptive=descriptive_summary(rows);pairs=make_pairs(rows);paired=summarize_pairs(pairs,seed,n_boot)
    comparison,audit=program_comparison(rows,period,session);levels=level_summary(comparison,seed,n_boot)
    strict_comparison,_=program_comparison(rows,period,session,rounding=True)
    fulltime=[r for r in comparison if r['study_form']=='очная']
    strict_pairs=make_pairs(rows,'rounding')
    outputs={'normalized_records.csv':rows,'descriptive_by_period_level_session.csv':descriptive,'paired_observations.csv':pairs,'paired_change_summary.csv':paired,'program_comparison.csv':comparison,'program_selection_audit.csv':audit,'level_comparison_summary.csv':levels,'rounding_sensitivity_levels.csv':level_summary(strict_comparison,seed,n_boot),'rounding_sensitivity_pairs.csv':summarize_pairs(strict_pairs,seed,n_boot),'known_fulltime_sensitivity.csv':level_summary(fulltime,seed,n_boot)}
    collisions=[r for r in rows if r['shared_vector_group']]
    outputs['shared_profile_aggregate_audit.csv']=[{k:r[k] for k in ['shared_vector_group','program_code','program_name','source_key','source_url','source_sha256','academic_year','session','passed_n','absolute_pct','quality_pct']} for r in collisions]
    for name,data in outputs.items():write_csv(output/name,data)
    cases=json.loads((reference/'orel_dropout_cases.json').read_text()) if (reference/'orel_dropout_cases.json').exists() else []
    case=cases[0] if cases else None
    if case:plots(output,levels,paired,case,period,session)
    summary=dict(schema_version=manifest.get('schema_version'),raw_rows=len(raw),source_documents=len(manifest.get('sources',[])),primary_rows=sum(r['included_primary'] for r in rows),primary_programs=len({r['program_id'] for r in rows if r['included_primary']}),independence_rows=sum(r['included_independence_sample'] for r in rows),rounding_sensitivity_rows=sum(r['included_rounding_sensitivity'] for r in rows),exclusion_counts=dict(Counter(flag for r in rows for flag in r['exclusion_reasons'].split(';') if flag)),warning_counts=dict(Counter(flag for r in rows for flag in r['warning_flags'].split(';') if flag)),period_counts=dict(Counter(r['academic_year'] for r in rows if r['included_primary'])),paired_units=len(pairs),paired_summary=paired,fixed_comparison=dict(academic_year=period,session=session,n_programs=len(comparison),levels=levels),possible_shared_vector_groups=len({r['shared_vector_group'] for r in collisions}),rounding_sensitivity_is_not_primary_exclusion=True,denominators_inferred=False,seed=seed,n_boot=n_boot,limitations=['Агрегированные строки одного вуза, не индивидуальные студенты и не репрезентативная выборка российских вузов','Повторные измерения учитываются на уровне программы; одинаковые профили разных лет не объявляются доказанной панелью','Пары ограничены одним исходным файлом, учебным годом, формой и подгруппой','Знаменатель сессии не восстановлен из процентов; веса численности студентов не применяются','Отбор по совместимости целых чисел предполагает обычное округление и используется только как анализ чувствительности','Полные совпадения между профилями являются кандидатами на общий агрегат, а не доказательством совпадения студентов; основной сравнительный анализ их исключает','Доверительные интервалы отражают вариацию между наблюдаемыми программами при bootstrap, а не случайный отбор из всех вузов'])
    (output/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (output/'flag_dictionary.json').write_text(json.dumps(REASONS,ensure_ascii=False,indent=2))
    (output/'dropout_case.json').write_text(json.dumps(case,ensure_ascii=False,indent=2))
    provenance={'reference_manifest_sha256':sha256(reference/'manifest.json'),'raw_csv_sha256':sha256(reference/'orel_raw.csv'),'script_sha256':sha256(__file__),'seed':seed,'n_boot':n_boot,'fixed_period':period,'fixed_session':session,'no_network_during_analysis':True,'output_hashes':{p.name:sha256(p) for p in sorted(output.glob('*')) if p.is_file() and p.name!='analysis_manifest.json'}}
    (output/'analysis_manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2))
    return {'normalized':rows,'descriptive':descriptive,'pairs':pairs,'paired_summary':paired,'program_comparison':comparison,'level_summary':levels,'summary':summary}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference-dir',type=Path);p.add_argument('--output-dir',type=Path,default=Path('orel_results'));p.add_argument('--period',default='2024/2025');p.add_argument('--session',choices=['winter','summer'],default='summer');p.add_argument('--seed',type=int,default=20261130);p.add_argument('--n-boot',type=int,default=4000)
    result=run_analysis(**vars(p.parse_args()));print(json.dumps(result['summary'],ensure_ascii=False,indent=2))

if __name__=='__main__':main()
