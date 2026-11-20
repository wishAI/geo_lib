import hashlib
import json
import subprocess
from types import SimpleNamespace

import pytest

from algorithms.widget_nesting_2d.gui import run


def arguments(tmp_path):
    source = tmp_path / 'input.json'
    source.write_text(json.dumps({'boards': [], 'widgets': [], 'config': {'seed': 9}}))
    return SimpleNamespace(input=str(source), output=str(tmp_path / 'captured'), seed=42,
                           beam_width=3, population_size=4, generations=2, rotation_step_degrees=15,
                           rotation_mode='free', candidate_mode=None, time_limit_seconds=2,
                           algorithms=['nfp', 'opennest', 'spyrrow'])


def test_comparison_captures_one_input_and_retains_all_engine_outcomes(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    monkeypatch.setattr(run, 'parse_args', lambda: args)
    inputs = []
    def engine(args, output, engine, seed):
        inputs.append((output / 'problem.json').read_bytes())
        if engine == 'nfp':
            (output / 'nfp_42.solution.json').write_text('{"placements": []}')
        return {'engine': engine, 'seed': seed, 'status': 'valid' if engine == 'nfp' else 'unsupported'}
    monkeypatch.setattr(run, 'execute_engine', engine)
    run.main()
    output = tmp_path / 'captured'
    record = json.loads((output / 'run.json').read_text())
    assert len(set(inputs)) == 1
    assert record['inputSha256'] == hashlib.sha256(inputs[0]).hexdigest()
    assert [r['engine'] for r in record['results']] == args.algorithms
    assert record['results'][1]['status'] == 'unsupported'
    assert record['startedAt'] < record['finishedAt']
    assert record['parameters']['population_size'] == 4
    assert record['parameters']['seed'] == 42
    assert record['validation'] == 'see_algorithm_results'
    assert not (output / 'opennest_42.solution.json').exists()


def test_cancelled_comparison_retains_completed_results_and_marks_remaining(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    monkeypatch.setattr(run, 'parse_args', lambda: args)
    def engine(args, output, engine, seed):
        if engine != 'nfp':
            raise KeyboardInterrupt()
        (output / 'nfp_42.solution.json').write_text('{}')
        return {'engine': engine, 'seed': seed, 'status': 'valid'}
    monkeypatch.setattr(run, 'execute_engine', engine)
    with pytest.raises(KeyboardInterrupt):
        run.main()
    record = json.loads((tmp_path / 'captured' / 'run.json').read_text())
    assert record['status'] == 'cancelled'
    assert [r['status'] for r in record['results']] == ['valid', 'cancelled', 'cancelled']
    assert record['finishedAt']


def test_timeout_kills_worker_and_records_no_fabricated_score(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    class Process:
        killed = False
        def communicate(self, timeout=None):
            if timeout:
                raise subprocess.TimeoutExpired('worker', timeout)
            return '', ''
        def kill(self):
            self.killed = True
    process = Process()
    monkeypatch.setattr(run.subprocess, 'Popen', lambda *a, **kw: process)
    row = run.execute_engine(args, tmp_path, 'opennest', 42)
    assert process.killed
    assert row['status'] == 'timeout'
    assert row['seed'] == 42
    assert 'score' not in row


def test_case_update_replays_exact_snapshot_with_benchmark_search_limits(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    args.case_comparison = True
    args.algorithms = ['nfp']
    source = run.Path(args.input)
    source.write_text('{"widgets":[{"id":"A","polygon":{"shell":[]},"quantity":4}],"boards":[],"config":{"seed":9}}')
    monkeypatch.setattr(run, 'parse_args', lambda: args)
    commands = []
    class Worker:
        returncode = 0
        def __init__(self, command, **kwargs):
            commands.append(command)
            result = run.Path(command[command.index('--result') + 1])
            result.write_text('{"status":"valid"}')
            result.with_suffix('.solution.json').write_text('{"placements":[]}')
        def communicate(self, timeout):
            return '', ''
    monkeypatch.setattr(run.subprocess, 'Popen', Worker)
    # Revision lookup also uses subprocess. Keep it separate from the worker.
    monkeypatch.setattr(run.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='abc'))
    run.main()
    output = run.Path(args.output)
    record = json.loads((output / 'run.json').read_text())
    assert (output / 'problem.json').read_bytes() == source.read_bytes()
    assert record['comparisonInput'] == args.input
    assert len(record['solverVersion']) == 64
    assert record['results'][0]['finishedAt']
    assert record['inputSummary']['pieces'] == 4
    assert '--preserve-search-config' not in commands[0]
    assert commands[0][commands[0].index('--seed') + 1] == '42'
