import random

from shapely.affinity import translate

from algorithms.widget_nesting_2d.case_library import build_case_library
from algorithms.widget_nesting_2d.problem import ProblemSpec
from algorithms.widget_nesting_2d.solver import SolverConfig, solve_problem, validate_solution, _build_runtime, _build_placement
from algorithms.widget_nesting_2d.benchmark import _result_from_placements
from algorithms.widget_nesting_2d.raster_start import raster_layout, _spread


def test_bitset_collision_spreading_matches_exhaustive_shifts():
    rng=random.Random(91)
    for _ in range(100):
        value=rng.getrandbits(128)
        count=rng.randrange(1,65)
        expected=0
        for shift in range(count):
            expected |= value >> shift
        assert _spread(value,count)==expected


def test_envelope_constructor_respects_offset_board_and_rotation_restriction():
    p=ProblemSpec.from_json({'boards':[{'id':'b','polygon':{'shell':[[-5,20],[55,20],[55,120],[-5,120]]}}],
        'widgets':[{'id':'tile','quantity':100,'allowed_angles_degrees':[90],
                    'polygon':{'shell':[[0,0],[10,0],[10,6],[0,6]]}}]})
    solution=solve_problem(p,time_limit_seconds=10)
    validate_solution(p,solution)
    assert len(solution.placements)==100
    assert all(p.rotation_degrees==90 for p in solution.placements)
    assert solution.search_stats['termination_reason']=='constructive_full_fit'


def test_raster_constructor_retains_and_reuses_a_real_hole():
    p=ProblemSpec.from_json({'boards':[{'id':'b','polygon':{'shell':[[0,0],[8,0],[8,8],[0,8]]}}],
        'widgets':[{'id':'frame','quantity':1,'allowed_angles_degrees':[0],
                    'polygon':{'shell':[[0,0],[8,0],[8,8],[0,8]],'holes':[[[2,2],[6,2],[6,6],[2,6]]]}},
                   {'id':'plug','quantity':1,'allowed_angles_degrees':[0],
                    'polygon':{'shell':[[0,0],[3,0],[3,3],[0,3]]}}]})
    cfg=SolverConfig.from_problem(p); boards,items=_build_runtime(p,cfg)
    raw=raster_layout(boards,items,None,resolution=128)
    placements=[_build_placement(items[k],boards[bi],bi,v.angle_degrees,translate(v.polygon,xoff=x,yoff=y))
                for k,bi,v,x,y in raw]
    s=_result_from_placements(p,cfg,placements,'raster',1)
    validate_solution(p,s)
    assert len(s.placements)==2
    assert len(next(p for p in s.placements if p.widget_id=='frame').polygon.interiors)==1


def test_large_constructor_deadline_preserves_partial_incumbent(monkeypatch):
    from algorithms.widget_nesting_2d import solver, constructive
    case=build_case_library(include_large=True)['large_tiles_100']
    p=ProblemSpec.from_json(case.problem)
    clock=[0.]
    def partial_then_expire(boards,items,deadline,tolerance):
        key=next(iter(items));v=items[key].rotation_variants[0]
        clock[0]=2.
        yield [(key,0,v,boards[0].bounds[0]-v.bounds[0],boards[0].bounds[1]-v.bounds[1])]
    monkeypatch.setattr(constructive,'envelope_layouts',partial_then_expire)
    monkeypatch.setattr(solver.time,'perf_counter',lambda:clock[0])
    s=solve_problem(p,time_limit_seconds=1)
    validate_solution(p,s)
    assert len(s.placements)==1
    assert len(s.skipped_item_ids)==99
    assert s.search_stats['budget_exhausted']


def test_mixed_catalog_has_real_diversity_and_valid_independent_witness():
    from shapely import normalize
    lib=build_case_library(include_diverse=True)
    case=lib['diverse_256']
    p=ProblemSpec.from_json(case.problem)
    assert len(p.widgets)==256
    assert len(case.problem['source']['families'])==17
    assert len({normalize(w.polygon.to_polygon(name=w.widget_id)).wkb for w in p.widgets})==256
    cfg=SolverConfig.from_problem(p);boards,items=_build_runtime(p,cfg)
    placements=[]
    for r in case.witness['placements']:
        item=items[r['item']];v=item.rotation_variants[0]
        placements.append(_build_placement(item,boards[0],0,0,
            translate(v.polygon,xoff=r['x']-v.bounds[0],yoff=r['y']-v.bounds[1])))
    s=_result_from_placements(p,cfg,placements,'independent_witness',0)
    validate_solution(p,s)
    assert len(s.placements)==256
    assert case.problem['source']['known_feasible']
    assert 'witness' not in case.problem
    assert not lib['source_mix_66_dense'].problem['source']['known_feasible']


def test_dense_free_rotation_improves_remainder_after_full_fit(monkeypatch):
    from itertools import islice
    from algorithms.widget_nesting_2d import raster_start
    from algorithms.widget_nesting_2d.benchmark import benchmark_problem

    raw = build_case_library(include_diverse=True)['simple_mix_128_dense'].problem
    problem = ProblemSpec.from_json(benchmark_problem(raw, 'free'))
    config = SolverConfig.from_problem(problem, {'seed': 42})
    search = raster_start.profile_layouts
    # Fix search effort across machines and exercise the solver's incumbent selection.
    monkeypatch.setattr(raster_start, 'profile_layouts', lambda boards, items, deadline, seed, partial_deadline:
                        islice(search(boards, items, float('inf'), seed=seed), 2))
    result = solve_problem(problem, config)
    validate_solution(problem, result, config=config)
    assert len(result.placements) == 128
    assert result.search_stats['non_cardinal_placements'] > 0
    assert result.max_rest_rectangle_area > .12 * result.board_metrics[0]['board_area']


def test_column_support_contains_exact_rotated_polygon_slices():
    from shapely.affinity import rotate
    from shapely.geometry import Polygon, box
    from algorithms.widget_nesting_2d.raster_start import _column_profile

    outline = Polygon([(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (4, 3), (4, 4), (0, 4)])
    for angle in (0, 17.321, 90):
        shape = translate(rotate(outline, angle), -31, 7)
        x0, y0, x1, y1 = shape.bounds
        step = (x1-x0)/23
        lower, upper = _column_profile(shape, step)
        for j, (bottom, top) in enumerate(zip(lower, upper)):
            slab = box(x0+j*step, y0, x0+(j+1)*step, y1)
            part = shape.intersection(slab)
            if part.area > 0:
                assert y0 + bottom <= part.bounds[1] + 1e-9
                assert y0 + top >= part.bounds[3] - 1e-9


def test_profile_search_preserves_restricted_angles_on_offset_boards():
    from itertools import islice
    from algorithms.widget_nesting_2d.raster_start import profile_layouts

    p = ProblemSpec.from_json({
        'boards': [{'id': name, 'polygon': {'shell': [[x, 5], [x+6, 5], [x+6, 11], [x, 11]]}}
                   for name, x in [('left', -14), ('right', 12)]],
        'widgets': [{'id': 'fixed', 'quantity': 2, 'allowed_angles_degrees': [90],
                     'polygon': {'shell': [[0, 0], [5, 0], [5, 4], [0, 4]]}},
                    {'id': 'free', 'quantity': 1, 'polygon': {'shell': [[0, 0], [3, .4], [1, 1]]}}]})
    config = SolverConfig.from_problem(p)
    boards, items = _build_runtime(p, config)
    for raw in islice(profile_layouts(boards, items, float('inf'), seed=3), 4):
        placements = [_build_placement(items[k], boards[bi], bi, v.angle_degrees, translate(v.polygon, x, y))
                      for k, bi, v, x, y in raw]
        result = _result_from_placements(p, config, placements, 'profile', 0)
        validate_solution(p, result, config=config)
        assert len(placements) == 3
        assert {p.board_index for p in placements} == {0, 1}


def test_converged_profile_packs_the_top_piece_under_a_bridge():
    from algorithms.widget_nesting_2d.raster_start import _column_profile, _fill_profile_gaps

    def rectangle(width, height):
        return {'shell': [[0, 0], [width, 0], [width, height], [0, height]]}

    problem = ProblemSpec.from_json({
        'boards': [{'id': 'offset', 'polygon': {'shell': [[10, 5], [20, 5], [20, 15], [10, 15]]}}],
        'widgets': [{'id': name, 'quantity': qty, 'polygon': rectangle(w, h), 'allowed_angles_degrees': [0]}
                    for name, qty, w, h in [('post', 2, 1, 4), ('bridge', 1, 10, 1), ('tile', 1, 2, 2)]]})
    config = SolverConfig.from_problem(problem)
    boards, items = _build_runtime(problem, config)
    layout = []
    for key, col, lift in [('post#1', 0, 0), ('post#2', 9, 0), ('bridge#1', 0, 4), ('tile#1', 3, 5)]:
        v = items[key].rotation_variants[0]
        layout.append((key, 0, v, 10+col-v.bounds[0], 5+lift-v.bounds[1]))

    def profile(widget, angle, width):
        v = items[f'{widget}#1'].rotation_variants[0]
        assert v.angle_degrees == angle
        lower, upper = _column_profile(v.polygon, width/100)
        return v, (lower, upper, upper.mean())

    compact = _fill_profile_gaps(layout, boards[0], 100, items, profile, float('inf'))
    placements = [_build_placement(items[k], boards[i], i, v.angle_degrees, translate(v.polygon, x, y))
                  for k, i, v, x, y in compact]
    result = _result_from_placements(problem, config, placements, 'profile', 0)
    validate_solution(problem, result, config=config)
    assert len(placements) == 4
    assert result.max_rest_rectangle_area == 50
    assert next(p for p in placements if p.widget_id == 'tile').polygon.bounds[3] <= 9
