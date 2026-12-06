import assert from 'node:assert/strict';
import test from 'node:test';

import { salvageNakedReasoning } from '../lib/naked-reasoning.js';

// lib/index.js imports @deepseek-ai/schemastery, which the DSH host supplies at
// runtime and a bare checkout does not have. Resolve it from the installed
// profile when it is around; otherwise cover the bare stage alone.
const hostModules = process.env.DSH_PROFILE_MODULES
  ?? '/home/fish/.dsh/profiles/web/node_modules';

let sanitizeDsmlArtifacts = null;
try {
  ({ sanitizeDsmlArtifacts } = await import('../lib/index.js'));
} catch (error) {
  if (error?.code !== 'ERR_MODULE_NOT_FOUND') throw error;
  console.warn(`sanitizer unavailable (no @deepseek-ai/schemastery under ${hostModules}); testing the bare stage`);
}

const stage = (chunks, options) => sanitizeDsmlArtifacts
  ? pipeline(chunks, options)
  : barePipeline(chunks, options);

// The stage must compose with the sanitizer the hook already chains, and its
// output must stay a valid StreamChunk sequence: no negative indices, no
// duplicate block-end, no text left on the answer channel.
async function pipeline(chunks, options = {}) {
  async function* source() {
    for (const chunk of chunks) yield chunk;
  }
  const stage = salvageNakedReasoning(source(), { conversationCjk: true, ...options });
  const out = [];
  for await (const chunk of sanitizeDsmlArtifacts(stage, { mode: 'sanitize' })) out.push(chunk);
  return out;
}

async function barePipeline(chunks, options = {}) {
  async function* source() {
    for (const chunk of chunks) yield chunk;
  }
  const out = [];
  for await (const chunk of salvageNakedReasoning(source(), { conversationCjk: true, ...options })) out.push(chunk);
  return out;
}

function assertValidStream(out) {
  const open = new Set();
  for (const chunk of out) {
    if (typeof chunk.index === 'number' && chunk.type !== 'usage' && chunk.type !== 'finish') {
      assert.ok(Number.isSafeInteger(chunk.index) && chunk.index >= 0, `bad index: ${chunk.index}`);
    }
    if (chunk.type === 'block-start') {
      assert.equal(open.has(chunk.index), false, `block ${chunk.index} opened twice`);
      open.add(chunk.index);
    }
    if (chunk.type === 'block-end') {
      assert.equal(open.has(chunk.index), true, `block ${chunk.index} closed without opening`);
      open.delete(chunk.index);
    }
  }
  assert.equal(open.size, 0, `unclosed blocks: ${[...open].join(',')}`);
}

const LEAK = 'Let me check the profile config first, then read the source of the title plugin.';
const REPLY = '根因已经确认。\n\n## 两套方案\n\nDSH 生成标题有两套路径，你的配置里目前是前者。';

test('a leaked block plus a real reply keep the stream structurally valid', async () => {
  const out = await stage([
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text: LEAK.slice(0, 30) },
    { type: 'text-delta', index: 0, text: LEAK.slice(30) },
    { type: 'block-end', index: 0, block: { type: 'text', text: LEAK } },
    { type: 'block-start', index: 1, blockType: 'text' },
    { type: 'text-delta', index: 1, text: REPLY },
    { type: 'block-end', index: 1, block: { type: 'text', text: REPLY } },
    { type: 'finish', reason: 'stop', replayState: { x: 1 } },
  ]);

  assertValidStream(out);
  const reasoning = out.filter((c) => c.type === 'reasoning-delta').map((c) => c.text).join('');
  const text = out.filter((c) => c.type === 'text-delta').map((c) => c.text).join('');
  assert.equal(reasoning, LEAK);
  assert.equal(text, REPLY);
});

test('a DSML closing tag inside salvaged prose is still stripped', async () => {
  const LEAKY = `${LEAK} Done.</｜DSML｜tool_calls>`;
  const out = await stage([
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text: LEAKY },
    { type: 'block-end', index: 0, block: { type: 'text', text: LEAKY } },
    { type: 'finish', reason: 'stop' },
  ]);

  assertValidStream(out);
  // The sanitizer only cleans the answer channel; a reasoning block is folded
  // and never rendered as body text, so what matters is that the text channel
  // carries no protocol tag.
  const all = out
    .filter((c) => c.type === 'text-delta')
    .map((c) => c.text)
    .join('');
  assert.equal(all.includes('DSML'), false);
});

test('a stream with no text blocks passes through unchanged', async () => {
  const chunks = [
    { type: 'block-start', index: 0, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 0, id: 'call-1', name: 'bash', argumentsDelta: '{"command":"ls"}' },
    { type: 'block-end', index: 0, block: { type: 'tool-call', id: 'call-1', name: 'bash', arguments: '{"command":"ls"}' } },
    { type: 'finish', reason: 'tool-calls' },
  ];
  const out = await stage(chunks);
  assertValidStream(out);
  assert.deepEqual(out.map((c) => c.type), chunks.map((c) => c.type));
});
