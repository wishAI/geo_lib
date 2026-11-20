"""Capture one immutable input and every requested algorithm result for a GUI run."""
import argparse
import hashlib
import json
import math
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from .. import solver
from ..benchmark import worker_timeout


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--algorithms', default='nfp')
    parser.add_argument('--case-comparison', action='store_true')
    parser.add_argument('--size-based-budget', action='store_true')
    parser.add_argument('--time-limit-seconds', type=float)
    gui, remaining = parser.parse_known_args()
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        args = solver._parse_args()
    finally:
        sys.argv = original
    engines = ['nfp', 'opennest', 'spyrrow']
    args.algorithms = engines if gui.algorithms == 'all' else gui.algorithms.split(',')
    if len(set(args.algorithms)) != len(args.algorithms) or set(args.algorithms) - set(engines):
        parser.error('Unknown or duplicate comparison method')
    args.case_comparison = gui.case_comparison
    args.size_based_budget = gui.size_based_budget and gui.time_limit_seconds is None
    if gui.time_limit_seconds is not None:
        if not math.isfinite(gui.time_limit_seconds) or gui.time_limit_seconds <= 0:
            parser.error('--time-limit-seconds must be finite and positive')
        args.time_limit_seconds = gui.time_limit_seconds
    return args


def worker_command(args, output, engine, seed):
    result = output / f'{engine}_{seed}.json'
    command = [sys.executable, '-m', 'algorithms.widget_nesting_2d.benchmark', '--worker',
               '--problem', str(output / 'problem.json'), '--result', str(result),
               '--engine', engine, '--seed', str(seed), '--matched-seconds', str(args.time_limit_seconds),
               '--sdk-seconds', str(args.time_limit_seconds)]
    if not getattr(args, 'case_comparison', False):
        command.extend(['--preserve-search-config', '--render'])
    return command


@dataclass
class Worker:
    process: subprocess.Popen
    stderr: BinaryIO
    started_at: str
    start: float
    expires: float


def stop_worker(process):
    if process.poll() is None:
        process.kill()
    process.wait()


def execute_engines(args, output, engines, seed, deadline):
    """Yield finished workers immediately. All comparison workers share one deadline."""
    workers = {}
    with ExitStack() as cleanup:
        for engine in engines:
            start = time.perf_counter()
            expires = start + args.worker_timeout
            if deadline is not None:
                expires = min(deadline, expires)
            if expires <= start:
                yield {'engine': engine, 'seed': seed, 'status': 'timeout',
                       'reason': 'Comparison deadline reached before launch', 'wall_seconds': 0.}
                continue
            errors = cleanup.enter_context(tempfile.TemporaryFile())
            started_at = datetime.now(timezone.utc).isoformat()
            print(f'Running {engine} on captured input, seed {seed}…', flush=True)
            process = subprocess.Popen(worker_command(args, output, engine, seed),
                                       stdout=subprocess.DEVNULL, stderr=errors)
            cleanup.callback(stop_worker, process)
            workers[engine] = Worker(process, errors, started_at, start, expires)
        while workers:
            for engine, worker in list(workers.items()):
                code = worker.process.poll()
                timeout = worker.expires - worker.start
                if code is None:
                    if time.perf_counter() < worker.expires:
                        continue
                    stop_worker(worker.process)
                    row = {'status': 'timeout', 'reason': f'Reached {timeout:.1f}s worker deadline'}
                else:
                    result = output / f'{engine}_{seed}.json'
                    if code or not result.exists():
                        log_size = worker.stderr.seek(0, 2)
                        worker.stderr.seek(max(0, log_size - 2000))
                        message = worker.stderr.read().decode(errors='replace')
                        row = {'status': 'error', 'reason': message or f'Worker exited {code} without a result'}
                    else:
                        row = json.loads(result.read_text())
                del workers[engine]
                row.update(engine=engine, seed=seed, startedAt=worker.started_at, hard_timeout_seconds=timeout,
                           finishedAt=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-worker.start)
                yield row
            if workers:
                until_deadline = min(w.expires for w in workers.values()) - time.perf_counter()
                time.sleep(max(0., min(.10, until_deadline)))


def input_summary(problem):
    widgets = problem['widgets']
    samples = sorted(widgets, key=lambda widget: -widget.get('quantity', 1))[:3]
    return {'types': len(widgets), 'pieces': sum(w.get('quantity', 1) for w in widgets),
            'boards': len(problem['boards']),
            'samples': [{'id': w['id'], 'polygon': w['polygon']} for w in samples]}


def main():
    start = time.perf_counter()
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    raw = json.loads(Path(args.input).read_text())
    summary = input_summary(raw)
    size_based = getattr(args, 'size_based_budget', False)
    comparison = getattr(args, 'case_comparison', False)
    policy = json.loads(Path(__file__).with_name('manifest.json').read_text())['workspace']['comparisonBudget']
    # Leave time for process teardown, artifact writes and the browser's next poll.
    deadline = start + policy['wallSeconds'] - 3 if comparison else None
    if size_based:
        blocks = max(1, math.ceil(summary['pieces'] / policy['piecesPerBlock']))
        args.time_limit_seconds = min(policy['maxSeconds'], blocks * policy['secondsPerBlock'])
    args.worker_timeout = worker_timeout(summary['pieces'], args.time_limit_seconds)
    overrides = {key: getattr(args, key) for key in ('seed', 'beam_width', 'population_size', 'generations', 'rotation_step_degrees', 'rotation_mode', 'candidate_mode') if getattr(args, key) is not None}
    if not comparison:
        raw.setdefault('config', {}).update(overrides)
    # Every adapter receives this exact snapshot, including original widget angle constraints.
    if comparison:
        shutil.copyfile(args.input, output / 'problem.json')
    else:
        (output / 'problem.json').write_text(json.dumps(raw, indent=2) + '\n')
    seed = args.seed if comparison else raw['config'].get('seed', 7)
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    run = {'id': output.name, 'caseId': Path(args.input).stem, 'startedAt': datetime.now(timezone.utc).isoformat(),
           'sourceRevision': revision.stdout.strip() or None, 'parameters': raw['config'],
           'inputSha256': hashlib.sha256((output / 'problem.json').read_bytes()).hexdigest(),
           'sourceSha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(solver.__file__).parent.glob('*.py'))},
           'timeLimitSeconds': args.time_limit_seconds, 'status': 'running', 'validation': 'pending',
           'algorithms': args.algorithms, 'results': [],
           'contract': {'matched_seconds': args.time_limit_seconds, 'hard_timeout_seconds': args.worker_timeout,
                        'size_based_budget': size_based, 'seeds': [seed],
                        'budget_note': 'Same requested time budget and captured input; local solver retains the selected population and generation limits. Inspect actual timings.',
                        'rotation_note': 'Original per-widget restrictions preserved. OpenNest approximates unconstrained free rotation in 5 degree steps.',
                        'spyrrow_contract': 'All-items strip feasibility probe; an oversized strip is inconclusive, with no partial-area score.'}}
    if comparison:
        run['contract'].update(wall_limit_seconds=policy['wallSeconds'],
                               hard_timeout_seconds=min(args.worker_timeout, deadline-start),
                               concurrent_workers=len(args.algorithms))
        run.update(caseId=Path(args.input).parent.name, comparisonInput=str(args.input),
                   inputSummary=summary)
        run['contract']['budget_note'] = 'Matched benchmark budget with population 12 and generation cap 100000.'
        run['contract']['rotation_note'] = raw.get('source', {}).get('rotation_variant')
        source_files = ['constructive.py', 'nfp.py', 'problem.py', 'raster_start.py', 'solver.py']
        digest = hashlib.sha256()
        for name in source_files:
            digest.update(f"{name}={run['sourceSha256'][name]}\n".encode())
        run['solverVersion'] = digest.hexdigest()
    def save():
        temporary = output / 'run.json.tmp'
        temporary.write_text(json.dumps(run, indent=2) + '\n')
        temporary.replace(output / 'run.json')
    save()
    def interrupted(signum, frame):
        raise KeyboardInterrupt('Run cancelled')
    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        batches = [args.algorithms] if comparison else [[e] for e in args.algorithms]
        for batch in batches:
            with closing(execute_engines(args, output, batch, seed, deadline)) as results:
                for row in results:
                    run['results'].append(row)
                    save()
                    print(json.dumps(row), flush=True)
                    if row['engine'] == 'nfp' and row['status'] == 'valid':
                        shutil.copyfile(output / f'nfp_{seed}.solution.json', output / 'solution.json')
                        image = output / f'nfp_{seed}.png'
                        if image.exists():
                            shutil.copyfile(image, output / 'nesting_layout.png')
        run.update(status='succeeded', validation='passed' if all(r['status'] == 'valid' for r in run['results']) else 'see_algorithm_results')
    except BaseException as error:
        status = 'cancelled' if isinstance(error, KeyboardInterrupt) else 'failed'
        run.update(status=status, validation='not_passed', error=str(error))
        completed = {r['engine'] for r in run['results']}
        for engine in args.algorithms:
            if engine not in completed:
                run['results'].append({'engine': engine, 'seed': seed, 'status': status,
                                       'reason': 'Comparison interrupted before this algorithm completed'})
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        run['finishedAt'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
