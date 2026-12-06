import assert from 'node:assert/strict';
import test from 'node:test';

import { salvageReasoningChannel } from '../lib/index.js';

// The DSH accumulator rejected negative indices, so any rewritten tag-salvage
// stream crashed at persistence. Every chunk this stage emits must survive a
// real push() from the installed host.
let accumulatorFactory = null;
try {
  const mod = await import('@deepseek-ai/dsh-llm/lib/index.js');
  const { AssistantStreamAccumulator } = mod;
  accumulatorFactory = () => new AssistantStreamAccumulator();
} catch {
  accumulatorFactory = null;
  console.warn('dsh-llm not importable here; index assertions only');
}

async function collect(chunks, options = {}) {
  async function* source() {
    for (const chunk of chunks) yield chunk;
  }
  const out = [];
  for await (const chunk of salvageReasoningChannel(source(), { mode: 'sanitize', ...options })) {
    out.push(chunk);
  }
  return out;
}

function assertAccumulatorSafe(out) {
  if (!accumulatorFactory) return;
  const acc = accumulatorFactory();
  for (const chunk of out) acc.push({ time: Date.now(), chunk });
}

const block = (index, text) => [
  { type: 'block-start', index, blockType: 'text' },
  { type: 'text-delta', index, text },
  { type: 'block-end', index, block: { type: 'text', text } },
];

test('tag salvage emits no negative index (regression: accumulator threw)', async () => {
  const out = await collect([
    ...block(0, '<thinking>weighing options quietly</thinking>The answer is 42.'),
    { type: 'finish', reason: 'stop' },
  ]);
  const indices = out.filter((c) => typeof c.index === 'number').map((c) => c.index);
  assert.equal(indices.some((i) => i < 0), false, `negative index present: ${indices.join(',')}`);
  assertAccumulatorSafe(out);
});

test('splitting one block keeps reasoning and answer channels correct', async () => {
  const out = await collect([
    ...block(0, '<thinking>first thought</thinking>Visible answer text.'),
    { type: 'finish', reason: 'stop' },
  ]);
  assertAccumulatorSafe(out);
  const reasoning = out.filter((c) => c.type === 'reasoning-delta').map((c) => c.text).join('');
  const text = out.filter((c) => c.type === 'text-delta').map((c) => c.text).join('');
  assert.equal(reasoning, 'first thought');
  assert.equal(text, 'Visible answer text.');
});

test('every emitted index is a non-negative safe integer', async () => {
  const out = await collect([
    ...block(0, '<thinking>alpha</thinking>beta'),
    ...block(1, 'plain answer'),
    ...block(2, '<thinking>gamma</thinking>delta'),
    { type: 'finish', reason: 'stop' },
  ]);
  for (const c of out) {
    if (typeof c.index !== 'number') continue;
    assert.ok(Number.isSafeInteger(c.index) && c.index >= 0, `bad index ${c.index}`);
  }
  assertAccumulatorSafe(out);
});

test('synthetic indices never collide with later upstream blocks', async () => {
  const out = await collect([
    ...block(0, '<thinking>early</thinking>answer part'),
    ...block(1, 'second block'),
    { type: 'finish', reason: 'stop' },
  ]);
  assertAccumulatorSafe(out);
  // Upstream block 1 must keep its identity, not be overwritten by a synthetic one.
  const ends = out.filter((c) => c.type === 'block-end');
  const textEnds = ends.filter((c) => c.block?.type === 'text');
  assert.equal(textEnds.some((c) => c.index === 1), true, 'upstream block 1 lost its block-end');
});

test('untouched stream passes through with original indices', async () => {
  const chunks = [
    ...block(0, 'normal answer'),
    ...block(1, 'another'),
    { type: 'finish', reason: 'stop' },
  ];
  const out = await collect(chunks);
  assert.deepEqual(out, chunks);
});
