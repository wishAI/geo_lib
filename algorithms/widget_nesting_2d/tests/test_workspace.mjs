import assert from 'node:assert/strict';
import {test} from 'node:test';
import {groupInputs,comparisonRows,preferredSeed,recordedTime} from '../gui/workspace.js';
import {comparisonSeconds, methodsToUpdate, comparisonOutcome} from '../gui/cases.js';
import {readFileSync} from 'node:fs';
test('larger cases refresh reference results with stale budgets or timeouts', () => {
  const manifest = JSON.parse(readFileSync(new URL('../gui/manifest.json', import.meta.url)));
  const policy = manifest.workspace.comparisonBudget;
  assert.deepEqual([4, 128, 1000, 100000].map(n => comparisonSeconds(n, policy)), [2, 8, 30, 30]);
  const rows = {opennest:{status:'valid', matched_seconds:2}, spyrrow:{status:'timeout', matched_seconds:8}};
  assert.deepEqual(methodsToUpdate(rows, 8), ['nfp', 'opennest', 'spyrrow']);
  rows.opennest.matched_seconds = 8;
  assert.deepEqual(methodsToUpdate(rows, 8), ['nfp', 'spyrrow']);
});
test('solver-only completion checks the requested run before reporting success', () => {
  const run = 'next', methods = ['nfp'];
  const rows = {nfp:{run:'previous', status:'valid'}, opennest:{run:'reference', status:'valid'}};
  assert.match(comparisonOutcome(run, methods, rows), /missing from the comparison/);
  rows.nfp.run = run;
  assert.match(comparisonOutcome(run, methods, rows, new Map()), /could not be displayed/);
  assert.equal(comparisonOutcome(run, methods, rows), 'Our solver updated.');
  rows.nfp.missing = true;
  assert.match(comparisonOutcome(run, methods, rows), /Layout missing/);
});
const row=(engine,seed,extra={})=>({id:`${engine}_${seed}`,report:'run/index.json',problem:'run/case/problem.json',case_id:'case',engine,seed,status:'valid',modifiedAt:'2026-10-10T01:02:03Z',...extra});
test('one input retains every algorithm and seed, including unsuccessful results',()=>{
  const groups=groupInputs([row('nfp',7),row('nfp',42),row('opennest',42),row('spyrrow',42,{status:'unsupported'})]);
  assert.equal(groups.length,1);assert.equal(groups[0].trials.length,4);
  assert.equal(preferredSeed(groups[0]),'42');
  assert.deepEqual(comparisonRows(groups[0],'42').map(r=>r.engine),['nfp','opennest','spyrrow']);
  assert.equal(comparisonRows(groups[0],7).length,1);
});
test('same case name never merges different snapshots or runs',()=>{
  const groups=groupInputs([row('nfp',42),row('opennest',42,{problem:'run/variant/problem.json'}),row('spyrrow',42,{report:'other/index.json'})]);
  assert.equal(groups.length,3);
});
test('stable input identity survives result ordering and additional algorithms',()=>{
  const first=groupInputs([row('nfp',42)]);
  const next=groupInputs([row('spyrrow',42),row('nfp',7),row('nfp',42)]);
  assert.equal(first[0].id,next[0].id);
});
test('seed comparison never substitutes a result from another seed',()=>{
  const group=groupInputs([row('nfp',7),row('opennest',42)])[0];
  assert.deepEqual(comparisonRows(group,7).map(r=>r.engine),['nfp']);
  assert.deepEqual(comparisonRows(group,123),[]);
});
test('timestamps distinguish recorded start from artifact modification and missing time',()=>{
  assert.match(recordedTime(row('nfp',7,{timeKind:'started'})),/^Started .*\d{2}:\d{2}:\d{2}$/);
  assert.match(recordedTime(row('nfp',7)),/^Updated /);
  assert.equal(recordedTime({}),'Time unavailable');
});
