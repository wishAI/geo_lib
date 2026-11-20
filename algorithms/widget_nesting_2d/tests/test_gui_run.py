import hashlib
import json
from types import SimpleNamespace

import pytest

from algorithms.widget_nesting_2d.gui import run


def arguments(tmp_path):
    source = tmp_path / 'input.json'
    source.write_text(json.dumps({'boards': [], 'widgets': [], 'config': {'seed': 9}}))
    return SimpleNamespace(input=str(source), output=str(tmp_path / 'captured'), seed=42,
                           beam_width=3, population_size=4, generations=2, rotation_step_degrees=15,
                           rotation_mode='free', candidate_mode=None, time_limit_seconds=2, worker_timeout=15,
                           algorithms=['nfp', 'opennest', 'spyrrow'])


def test_explicit_search_limit_overrides_size_based_default(monkeypatch):
    monkeypatch.setattr(run.sys, 'argv', ['run', '--case-comparison', '--size-based-budget',
                                         '--time-limit-seconds=5', '--input', 'case', '--output', 'run'])
    args = run.parse_args()
    assert args.time_limit_seconds == 5
    assert not args.size_based_budget


def test_comparison_captures_one_input_and_retains_all_engine_outcomes(tmp_path, monkeypatch):
    args = arguments(tmp_path)
    monkeypatch.setattr(run, 'parse_args', lambda: args)
    inputs = []
    def batch(args, output, engines, seed, deadline):
        engine, = engines
        inputs.append((output / 'problem.json').read_bytes())
        if engine == 'nfp':
            (output / 'nfp_42.solution.json').write_text('{"placements": []}')
        yield {'engine': engine, 'seed': seed, 'status': 'valid' if engine == 'nfp' else 'unsupported'}
    monkeypatch.setattr(run, 'execute_engines', batch)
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
    def batch(args, output, engines, seed, deadline):
        engine, = engines
        if engine != 'nfp':
            raise KeyboardInterrupt()
        (output / 'nfp_42.solution.json').write_text('{}')
        yield {'engine': engine, 'seed': seed, 'status': 'valid'}
    monkeypatch.setattr(run, 'execute_engines', batch)
    with pytest.raises(KeyboardInterrupt):
        run.main()
    record = json.loads((tmp_path / 'captured' / 'run.json').read_text())
    assert record['status'] == 'cancelled'
    assert [r['status'] for r in record['results']] == ['valid', 'cancelled', 'cancelled']
    assert record['finishedAt']


@pytest.mark.parametrize('cancel', [False, True])
def test_workers_share_deadline_and_publish_fast_result_first(tmp_path, monkeypatch, cancel):
    args = arguments(tmp_path)
    processes = {}
    clock = [10.]
    class Process:
        def __init__(self, command, **kwargs):
            self.engine = command[command.index('--engine')+1]
            self.killed = False
            processes[self.engine] = self
            if self.engine == 'nfp':
                (tmp_path / 'nfp_42.json').write_text('{"status":"valid"}')
        def poll(self):
            return 0 if self.engine == 'nfp' or self.killed else None
        def kill(self):
            self.killed = True
        def wait(self):
            assert self.poll() is not None
    monkeypatch.setattr(run.subprocess, 'Popen', Process)
    monkeypatch.setattr(run.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(run.time, 'sleep', lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    results = run.execute_engines(args, tmp_path, ['opennest', 'nfp', 'spyrrow'], 42, deadline=12.)
    first = next(results)
    assert first['engine'] == 'nfp' and first['status'] == 'valid'
    assert len(processes) == 3 and clock[0] == 10.
    if cancel:
        results.close()
        assert processes['opennest'].killed and processes['spyrrow'].killed and clock[0] == 10.
        return
    rest = list(results)
    assert len(rest) == 2 and clock[0] == 12.
    for row in rest:
        assert processes[row['engine']].killed and row['status'] == 'timeout' and 'score' not in row


@pytest.mark.parametrize(('pieces', 'seconds', 'hard_limit'), [(4, 2, 15), (128, 8, 50), (1000, 30, 57)])
def test_case_update_replays_exact_snapshot_with_benchmark_search_limits(tmp_path, monkeypatch, pieces, seconds, hard_limit):
    args = arguments(tmp_path)
    args.case_comparison = True
    args.size_based_budget = True
    args.algorithms = ['nfp']
    source = run.Path(args.input)
    source.write_text(json.dumps({'widgets': [{'id': 'A', 'polygon': {'shell': []}, 'quantity': pieces}],
                                  'boards': [], 'config': {'seed': 9}}))
    monkeypatch.setattr(run, 'parse_args', lambda: args)
    commands = []
    class Worker:
        returncode = 0
        def __init__(self, command, **kwargs):
            commands.append(command)
            result = run.Path(command[command.index('--result') + 1])
            result.write_text('{"status":"valid"}')
            result.with_suffix('.solution.json').write_text('{"placements":[]}')
        def poll(self):
            return 0
        def wait(self):
            return 0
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
    assert record['inputSummary']['pieces'] == pieces
    assert record['timeLimitSeconds'] == seconds
    assert record['contract']['hard_timeout_seconds'] == pytest.approx(hard_limit)
    assert record['contract']['wall_limit_seconds'] == 60
    for option in ['--matched-seconds', '--sdk-seconds']:
        assert float(commands[0][commands[0].index(option) + 1]) == seconds
    assert '--preserve-search-config' not in commands[0]
    assert commands[0][commands[0].index('--seed') + 1] == '42'
