import assert from 'node:assert/strict';
import test from 'node:test';

import {
  cjkRatio,
  classifyNakedText,
  conversationIsCjk,
  hasStructure,
  salvageNakedReasoning,
} from '../lib/naked-reasoning.js';

// Fixtures are verbatim blocks from the session that leaked to the answer
// channel (provider agent2api, model deepseek-v4.1-flash, reasoningEffort max).
const LEAKED = [
  'check the cordis.patch.yml in ~/.dsh/profiles/web/, and find how titles are set. Let me search the DSH checkout for title generation code.',
  'Let me look for the session titles bundle in the profile and in the checkout.',
  'So the profile already has first-prompt-llm enabled. But the user says titles are truncated first few chars of input.',
  'Now let\'s read the sources: dsh-session-title-llm (base), first-prompt',
  'A title-llm-request exists in that session. Let\'s inspect the events: user/message text and resulting title.',
  'Logs are old (Nov 21) — logging may be off now. Let me redo the survey; the first command returned no output.',
  'Hmm, `ls -d */*/` gives nothing? Because the workspace dir names contain',
  'The model returned an empty response. Please retry.',
];

// Real replies from the same session: Chinese prose, usually with markdown.
const REPLIES = [
  `有办法，而且这套机制一直是开着的；问题出在你自己 profile 里的一行配置上。我已经���好了。

## 两套方案的实际状态

DSH 生成标题有两套路径，你的配置里目前是前者。`,
  `核过了，这个会话在工作区里一个文件都没产生。

证据：这次会话一共 75 次 bash、3 次 read、1 次 edit。bash 全是读（grep/find/ls）。`,
  `这份个人配置里已经做了替换。我来读取那段配置和三个标题策略的源码。`,
  `按你选的来，只删根目录那 9 个，\`.modetest/\` 原样留着。`,
  `要测三件事：新会话第一句是否触发了模型请求、请求是否成功、标题是否不再是截断。`,
];

test('cjkRatio separates Chinese prose from Latin prose', () => {
  assert.ok(cjkRatio(REPLIES[0]) > 0.25);
  assert.ok(cjkRatio(LEAKED[0]) < 0.05);
  assert.equal(cjkRatio(''), 0);
});

test('hasStructure recognises markdown a real reply carries', () => {
  assert.equal(hasStructure('## 两套方案的实际状态\n内容'), true);
  assert.equal(hasStructure('- 第一项\n- 第二项'), true);
  assert.equal(hasStructure('```js\nconst a = 1\n```'), true);
  assert.equal(hasStructure(LEAKED[0]), false);
});

test('leaked reasoning prose is moved out of the answer channel', () => {
  for (const text of LEAKED) {
    const verdict = classifyNakedText(text, { conversationCjk: true, final: true });
    assert.equal(verdict, 'reasoning', `should salvage: ${text.slice(0, 40)}`);
  }
});

test('genuine Chinese replies are never salvaged', () => {
  for (const text of REPLIES) {
    const verdict = classifyNakedText(text, { conversationCjk: true, final: true });
    assert.equal(verdict, 'text', `must stay text: ${text.slice(0, 40)}`);
  }
});

test('guarding is inert outside a Chinese conversation', () => {
  for (const text of LEAKED) {
    assert.equal(classifyNakedText(text, { conversationCjk: false, final: true }), 'text');
  }
});

test('an unfinished short block is not decided early', () => {
  assert.equal(classifyNakedText('Let me', { conversationCjk: true, final: false }), 'text');
  assert.equal(classifyNakedText('Let me', { conversationCjk: true, final: true }), 'reasoning');
});

test('conversationIsCjk reads the latest user turn and ignores reminders', () => {
  const messages = [
    { role: 'user', content: [{ type: 'text', text: '每次会话的session标题 我看基本都是 我输入字段的前面几个字的截取，非常不智能' }] },
  ];
  assert.equal(conversationIsCjk(messages), true);
  assert.equal(conversationIsCjk([{ role: 'user', content: 'What is the session title policy here?' }]), false);
  assert.equal(
    conversationIsCjk([
      { role: 'user', content: '写个提示词' },
      { role: 'user', content: '<system-reminder>Time sampled while preparing turn 1</system-reminder>' },
    ]),
    true,
  );
});

// Drives the stage with a chunk script and collects what it forwards.
async function run(chunks, options = {}) {
  async function* source() {
    for (const chunk of chunks) yield chunk;
  }
  const out = [];
  for await (const chunk of salvageNakedReasoning(source(), { conversationCjk: true, ...options })) {
    out.push(chunk);
  }
  return out;
}

const streamOf = (text, { index = 0, parts = 4 } = {}) => {
  const chunks = [{ type: 'block-start', index, blockType: 'text' }];
  const size = Math.ceil(text.length / parts);
  for (let i = 0; i < text.length; i += size) {
    chunks.push({ type: 'text-delta', index, text: text.slice(i, i + size) });
  }
  chunks.push({ type: 'block-end', index, block: { type: 'text', text } });
  return chunks;
};

test('a salvaged block keeps its upstream index and closes with a reasoning payload', async () => {
  const text = LEAKED[2];
  const out = await run(streamOf(text));

  assert.equal(out[0].type, 'block-start');
  assert.equal(out.at(-1).type, 'block-end');
  // Every payload chunk of the block is a reasoning delta: nothing leaks back
  // into the answer channel, and the original block-start is withheld.
  assert.equal(out[0].blockType, 'reasoning');
  assert.equal(out[0].index, 0);
  assert.equal(out.filter((c) => c.type === 'text-delta').length, 0);
  assert.equal(out.filter((c) => c.type === 'reasoning-delta').map((c) => c.text).join(''), text);
  assert.equal(out.filter((c) => c.type === 'reasoning-delta').every((c) => c.index === 0), true);
  const end = out.at(-1);
  assert.deepEqual(end.block, { type: 'reasoning', text });
  assert.equal(end.index, 0);
  // Exactly one block-end: the upstream one is consumed, not duplicated.
  assert.equal(out.filter((c) => c.type === 'block-end').length, 1);
});

test('a real reply passes through with its text blocks intact', async () => {
  const text = REPLIES[0];
  const out = await run(streamOf(text));

  assert.equal(out.filter((c) => c.type === 'block-start').every((c) => c.blockType === 'text'), true);
  assert.equal(out.filter((c) => c.type === 'reasoning-delta').length, 0);
  const joined = out.filter((c) => c.type === 'text-delta').map((c) => c.text).join('');
  assert.equal(joined, text);
  assert.deepEqual(out.at(-1).block, { type: 'text', text });
});

test('every forwarded index stays a non-negative safe integer', async () => {
  const out = await run([
    ...streamOf(LEAKED[0], { index: 0 }),
    ...streamOf(REPLIES[1], { index: 1 }),
    ...streamOf(LEAKED[4], { index: 2 }),
  ]);
  for (const c of out) {
    if (typeof c.index !== 'number') continue;
    assert.ok(Number.isSafeInteger(c.index) && c.index >= 0, `bad index ${c.index}`);
  }
});

test('tool calls between blocks do not disturb the decision', async () => {
  const chunks = [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text: LEAKED[1] },
    { type: 'block-end', index: 0, block: { type: 'text', text: LEAKED[1] } },
    { type: 'block-start', index: 1, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 1, id: 'call-1', name: 'bash', argumentsDelta: '{"command":"ls"}' },
    { type: 'block-end', index: 1, block: { type: 'tool-call', id: 'call-1', name: 'bash', arguments: '{"command":"ls"}' } },
  ];
  const out = await run(chunks);

  assert.equal(out.find((c) => c.type === 'block-start' && c.index === 0).blockType, 'reasoning');
  const toolStart = out.find((c) => c.type === 'block-start' && c.index === 1);
  assert.equal(toolStart.blockType, 'tool-call');
  assert.equal(out.filter((c) => c.type === 'tool-call-delta').length, 1);
});

test('finish drops replayState once a block was rewritten', async () => {
  const chunks = [
    ...streamOf(LEAKED[0]),
    { type: 'finish', reason: 'stop', replayState: { anything: true } },
  ];
  const out = await run(chunks);
  const finish = out.at(-1);
  assert.equal(finish.type, 'finish');
  assert.equal(Object.hasOwn(finish, 'replayState'), false);
});

test('an audit-mode pass reports the span without rewriting the stream', async () => {
  const seen = [];
  const out = await run(streamOf(LEAKED[0]), { mode: 'audit', onArtifact: (x) => seen.push(x) });
  assert.equal(out.filter((c) => c.type === 'reasoning-delta').length, 0);
  assert.equal(out.filter((c) => c.type === 'text-delta').length > 0, true);
  assert.equal(seen.length, 1);
  assert.equal(seen[0].type, 'naked-reasoning');
});
