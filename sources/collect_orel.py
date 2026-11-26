"""Read a fixed public reference snapshot; network extraction is opt-in."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

SCHEMA_VERSION = 'orel-facts-1.0'
RAW_FIELDS = ['record_id','source_key','source_url','source_sha256','catalog_year','source_format','source_page','source_table','source_row','source_period_index','program_code_raw','program_name_raw','subgroup_raw','study_form_raw','course_raw','academic_year_raw','session_raw','passed_n_raw','absolute_pct_raw','quality_pct_raw','denominator_n_raw','is_total_raw','raw_row_json','header_raw','structural_flags']


def default_reference_dir():
    here = Path(__file__).resolve().parent
    candidates = [here / 'data' / 'reference', here.parent / 'data' / 'reference', Path.cwd() / 'data' / 'reference']
    return next((p for p in candidates if (p/'manifest.json').is_file()), candidates[0])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or (list(rows[0]) if rows else RAW_FIELDS), extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def verify_reference(reference_dir=None):
    reference_dir = Path(reference_dir or default_reference_dir())
    manifest = json.loads((reference_dir/'manifest.json').read_text(encoding='utf-8'))
    for filename, expected in manifest['artifacts'].items():
        actual = sha256(reference_dir/filename)
        if actual != expected:
            raise ValueError(f'Checksum mismatch for {filename}: expected {expected}, received {actual}')
    return manifest


def load_verified(reference_dir=None):
    reference_dir = Path(reference_dir or default_reference_dir())
    verify_reference(reference_dir)
    with (reference_dir/'orel_raw.csv').open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def canonical_fact(row, metadata):
    """Only source facts and extraction provenance enter the reference CSV."""
    mapping = {'program_code_raw':'program_code','program_name_raw':'program_name','study_form_raw':'study_form','course_raw':'course','academic_year_raw':'academic_year','session_raw':'session','denominator_n_raw':'denominator_n','is_total_raw':'is_total','raw_row_json':'raw_row'}
    result = {field: row.get(mapping.get(field, field), '') for field in RAW_FIELDS}
    for field in ['source_key','source_url','source_sha256','catalog_year','source_format']:
        result[field] = metadata.get(field, result.get(field,''))
    for metric in ['passed_n','absolute_pct','quality_pct']:
        if metric+'_raw' not in row:
            raise ValueError('Source cell text is required: '+metric+'_raw')
        result[metric+'_raw'] = row[metric+'_raw']
    for field in ['study_form_raw','course_raw']:
        result[field] = result[field] or 'unknown'
    result['program_name_raw'] = row.get('program_name') or metadata['program_name']
    result['structural_flags']=';'.join(f for f in str(result.get('structural_flags','')).split(';') if f in ['duplicate_metric_period_columns','cohort_year_context_unconfirmed','course_spans_multiple_academic_years'])
    locator = '|'.join(str(result.get(k,'')) for k in ['source_key','source_url','source_sha256','source_page','source_table','source_row','source_period_index','academic_year_raw','session_raw'])
    result['record_id'] = hashlib.sha256(locator.encode('utf-8')).hexdigest()[:24]
    return result


def extract_source(path, metadata):
    path=Path(path);metadata=dict(metadata)
    metadata['source_sha256']=sha256(path)
    metadata.setdefault('source_format',path.suffix.lower().lstrip('.'))
    if metadata['source_format']=='docx':
        from extract_docx import extract_docx
        extracted=extract_docx(path,metadata)
    elif metadata['source_format']=='pdf':
        from extract_pdf import extract_pdf
        extracted=extract_pdf(path,metadata)
    else:
        raise ValueError('Supported source types: docx and pdf')
    extracted['facts']=[canonical_fact(row,metadata) for row in extracted['rows']]
    return extracted


def _download(url, destination, attempts=3):
    import requests
    last=None
    for attempt in range(attempts):
        try:
            response=requests.get(url,timeout=(15,60),headers={'User-Agent':'OGU educational data research/1.0'})
            response.raise_for_status()
            if not (response.content.startswith(b'%PDF') or response.content.startswith(b'PK')):
                raise ValueError('The server did not return PDF/DOCX bytes; an HTML or access screen was returned')
            Path(destination).write_bytes(response.content)
            return
        except (requests.RequestException,ValueError) as exc:
            last=exc
            if attempt+1<attempts:time.sleep(1+attempt)
    raise RuntimeError(f'Could not download {url}: {last}')


def collect(reference_dir=None, output_dir=None, refresh=False, urls=None, cache_dir=None):
    """Default: verify and optionally copy the fixed snapshot, without network.

    refresh=True: extract all manifest sources to a NEW output snapshot.
    urls=[...]: extract selected known URLs. The fixed reference is not overwritten.
    """
    reference_dir=Path(reference_dir or default_reference_dir())
    manifest=verify_reference(reference_dir)
    if not refresh and not urls:
        if output_dir:
            output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
            if output.resolve()!=reference_dir.resolve():
                for name in list(manifest['artifacts'])+['manifest.json']:
                    shutil.copy2(reference_dir/name,output/name)
        return manifest
    if output_dir is None:
        raise ValueError('Provide output_dir for optional network extraction; the fixed reference is immutable')
    output=Path(output_dir)
    if output.resolve()==reference_dir.resolve():
        raise ValueError('Refresh must write to a new snapshot directory')
    output.mkdir(parents=True,exist_ok=True)
    cache=Path(cache_dir or output/'source_cache');cache.mkdir(parents=True,exist_ok=True)
    specs=manifest['sources']
    if urls:
        known={s['source_url']:s for s in specs}
        missing=set(urls)-set(known)
        if missing:raise ValueError('URL not in the verified source manifest: '+str(sorted(missing)))
        specs=[known[url] for url in urls]
    facts=[];sources=[];issues=[]
    for source in specs:
        spec=dict(source);path=cache/(spec['source_key']+'.'+spec['source_format'])
        try:
            if refresh or not path.exists():_download(spec['source_url'],path)
            actual=sha256(path)
            if not refresh and actual!=spec['source_sha256']:
                raise ValueError('Cached source checksum differs; use refresh=True to create a new version explicitly')
            spec['content_changed_from_reference']=actual!=spec['source_sha256']
            spec['source_sha256']=actual
            result=extract_source(path,spec);facts.extend(result['facts']);sources.append(spec)
            issues.extend(result['issues'])
        except Exception as exc:issues.append({'source_key':spec['source_key'],'error':str(exc)})
    write_csv(output/'orel_raw.csv',facts,RAW_FIELDS)
    (output/'extraction_issues.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2),encoding='utf-8')
    new=dict(schema_version=SCHEMA_VERSION,sources=sources,artifacts={'orel_raw.csv':sha256(output/'orel_raw.csv'),'extraction_issues.json':sha256(output/'extraction_issues.json')},rows=len(facts),network_refresh=True,partial=bool(issues))
    (output/'manifest.json').write_text(json.dumps(new,ensure_ascii=False,indent=2),encoding='utf-8')
    return new


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--url',action='append',dest='urls')
    args=parser.parse_args()
    result=collect(**vars(args))
    print(json.dumps({'schema_version':result.get('schema_version'),'rows':result.get('rows'),'sources':len(result.get('sources',[])),'network_refresh':result.get('network_refresh',False),'partial':result.get('partial',False)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
