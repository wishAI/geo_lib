"""Small case catalog for the nesting comparison workspace."""
import json
import re
from functools import lru_cache

ENGINES = ('nfp', 'opennest', 'spyrrow')
RUN_ROOT = 'algorithms/widget_nesting_2d/outputs/gui_runs'


@lru_cache(maxsize=256)
def _document(path, modified, size):
    return json.loads(path.read_bytes())


def _read(path):
    stat = path.stat()
    return _document(path, stat.st_mtime_ns, stat.st_size)


def progress(root, run_id):
    if not re.fullmatch('[0-9a-f]{12}', run_id):
        return None
    try:
        run = _read(root / RUN_ROOT / run_id / 'run.json')
    except (OSError, ValueError):
        return None
    if not run.get('comparisonInput'):
        return None
    return {'case': run['caseId'], 'methods': run['algorithms'],
            'completed': [r['engine'] for r in run['results']],
            'wallSeconds': run['contract'].get('wall_limit_seconds')}


def _file(directory, name):
    path = directory / name
    return path if not path.is_symlink() and path.is_file() else None


def _case_dir(root, name):
    path = root / name
    return path if not path.is_symlink() and path.is_dir() else None


def _roots(candidates, relative):
    return [path for _, path in candidates(relative) if path.is_dir()]


def _settings(manifest):
    suite = manifest['workspace']['comparisonRoot']
    example = next(e for e in manifest['examples'] if e['id'] == 'case_comparison')
    cases = next(p['choices'] for p in example['parameters'] if p['id'] == 'case')
    return suite, cases


def _summary(problem):
    widgets = problem['widgets']
    samples = sorted(widgets, key=lambda w: -w.get('quantity', 1))[:3]
    return {'types': len(widgets), 'pieces': sum(w.get('quantity', 1) for w in widgets),
            'boards': len(problem['boards']),
            'samples': [{'id': w['id'], 'polygon': w['polygon']} for w in samples]}


def catalog(manifest, candidates):
    suite, cases = _settings(manifest)
    roots = _roots(candidates, suite)
    entries = {key: {'methods': {}} for key in cases}

    def add(row, case, directory, budget, run=None):
        engine = row.get('engine')
        if row.get('seed') != 42 or engine not in ENGINES:
            return
        result = {key: row[key] for key in ('status', 'reason', 'placed_count', 'requested_count', 'solve_seconds') if key in row}
        result['matched_seconds'] = budget
        result['score'] = {key: row['score'][key] for key in ('placed_ratio_vs_requested', 'max_rest_rectangle_area') if key in row.get('score', {})}
        if row.get('status') == 'valid':
            # Record a missing layout even when a score survived.
            result['missing'] = not directory or not _file(directory, f'{engine}_42.solution.json')
        if run:
            result.update(run=directory.name, version=run.get('solverVersion'), tested=row.get('finishedAt'))
        elif engine == 'nfp':
            result['version'] = row.get('source_sha256', {}).get('solver.py')
        entries[case]['methods'][engine] = result

    for root in reversed(roots):
        report = _file(root, 'analysis.json') or _file(root, 'index.json')
        if report:
            document = _read(report)
            budget = document.get('contract', {}).get('matched_seconds')
            for row in document.get('results', []):
                case = row.get('case_id')
                if case in entries:
                    add(row, case, _case_dir(root, case), budget)

    runs = []
    for root in _roots(candidates, RUN_ROOT):
        for folder in root.iterdir():
            if folder.is_symlink() or not re.fullmatch('[0-9a-f]{12}', folder.name):
                continue
            record = _file(folder, 'run.json') if folder.is_dir() else None
            if not record:
                continue
            try:
                run = _read(record)
            except (OSError, ValueError):
                continue
            case = run.get('caseId')
            if (case in entries and run.get('status') in ('running', 'succeeded')
                    and (run.get('timeLimitSeconds') == 2 or run.get('contract', {}).get('size_based_budget'))
                    and run.get('comparisonInput') == f'{suite}/{case}/problem.json'):
                runs.append((folder, run))
    # Keep legacy two-second rows until each method has a size-based result.
    # Older clients can still publish two-second reruns after the switch.
    def run_order(pair):
        run = pair[1]
        latest = run.get('finishedAt') or max((r.get('finishedAt', '') for r in run.get('results', [])), default='')
        return bool(run.get('contract', {}).get('size_based_budget')), latest

    for folder, run in sorted(runs, key=run_order):
        case = run['caseId']
        for row in run.get('results', []):
            add(row, case, folder, run.get('timeLimitSeconds'), run)
        if run.get('inputSummary'):
            entries[case]['summary'] = run['inputSummary']

    for case, entry in entries.items():
        if 'summary' not in entry:
            for root in roots:
                folder = _case_dir(root, case)
                problem = folder and _file(folder, 'problem.json')
                if problem:
                    entry['summary'] = _summary(_read(problem))
                    break
    return entries


def geometry(manifest, candidates, case, method, run):
    suite, cases = _settings(manifest)
    if case not in cases or method not in ('input', *ENGINES):
        raise ValueError('Unknown nesting case or method')
    if run and (method == 'input' or not re.fullmatch('[0-9a-f]{12}', run)):
        raise ValueError('Invalid nesting run')
    for root in _roots(candidates, RUN_ROOT if run else suite):
        folder = _case_dir(root, run or case)
        if not folder:
            continue
        if run:
            record = _file(folder, 'run.json')
            if not record or _read(record).get('comparisonInput') != f'{suite}/{case}/problem.json':
                continue
        path = _file(folder, 'problem.json' if method == 'input' else f'{method}_42.solution.json')
        if path:
            return path
    return None
