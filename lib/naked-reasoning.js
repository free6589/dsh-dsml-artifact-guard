/**
 * Salvages reasoning a model wrote into the answer channel with no markup at all.
 *
 * The tag-driven path in `salvageReasoningChannel` needs a `<think` / `<reasoning`
 * marker to find the boundary. Some OpenAI-compatible gateways flatten a
 * reasoning model's chain of thought straight into `delta.content`, so the
 * harness receives plain `text-delta` chunks for what is really thinking. There
 * is no field left to read: the split already happened upstream and the
 * information is gone. This stage therefore decides from the prose itself.
 *
 * The guard is deliberately narrow. It only runs when the conversation is
 * Chinese and the block is not: in that setting an unstructured block with
 * almost no CJK is, in practice, the model narrating its own investigation
 * ("Let me check…", "Wait —", "So the profile already…"). A Chinese answer that
 * quotes English is still mostly Chinese, and any block carrying markdown
 * structure is left alone, so real replies stay in the answer channel.
 *
 * Chunks reuse the upstream block index untouched. Synthesising an index would
 * break `AssistantStreamAccumulator`, which rejects a negative index, and would
 * leave gaps the chat client renders as holes. The block type is settled before
 * the first delta leaves, so a streamed reply never jumps between channels.
 */

/** Strong first-person investigation openers, matched at the start of a block. */
const OPENER = /^(?:let me\b|let's\b|let us\b|now[,\s]+let|wait\b|hmm\b|actually\b|okay\b|i need to\b|i should\b|i'll\b|we need to\b|next,?\s+i)/i;

/** Meta-narration vocabulary: the model talking about the work rather than doing it. */
const META = /\b(let me|let's|i need to|i should|i'll|we need|the user|the question|the request|the task|wait\b|hmm\b|actually\b|so the|now let|next step|let us)\b/gi;

/** Markdown structure that marks a real reply rather than narration. */
const STRUCTURE = [
  /^#{1,6}\s/m,
  /^\s*[-*+]\s+/m,
  /^\s*\d+[.)]\s+/m,
  /^\s*\|.*\|/m,
  /^\s*>/m,
  /^```/m,
  /\n```/,
  /\*\*[^*\n]+\*\*/,
];

const CJK = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/g;
const MIN_DECIDE = 48;

/** Share of CJK characters in a string; 0 for text with none. */
export function cjkRatio(text) {
  if (typeof text !== 'string' || text.length === 0) return 0;
  const hits = text.match(CJK);
  return (hits ? hits.length : 0) / text.length;
}

/** Whether a block carries markdown that only a real reply would have. */
export function hasStructure(text) {
  const body = text.startsWith('```') ? '' : text;
  return STRUCTURE.some((re) => re.test(body)) || /```/.test(text);
}

/** Count distinct meta-narration markers, capped so one repeated word cannot decide alone. */
export function metaStrength(text) {
  const seen = new Set();
  for (const m of text.matchAll(META)) seen.add(m[1].toLowerCase());
  return seen.size;
}

/**
 * Classify one answer-channel block.
 * @param text - the block's text as received so far.
 * @param options - `conversationCjk` (the request is Chinese), `priorReasoning`
 *   (an earlier block of this same stream was already salvaged), `final`
 *   (no more deltas will arrive, so decide with what is buffered).
 * @returns `'reasoning'` to move the block, otherwise `'text'`.
 */
export function classifyNakedText(text, { conversationCjk = false, priorReasoning = false, final = false } = {}) {
  const body = typeof text === 'string' ? text : '';
  if (!conversationCjk) return 'text';
  if (body.trim().length === 0) return 'text';
  if (hasStructure(body)) return 'text';

  const jsonish = /^\s*[[{]/.test(body);
  if (jsonish) return 'text';

  const ratio = cjkRatio(body);
  // A mostly-Chinese block is an answer, whatever else it contains.
  if (ratio >= 0.25) return 'text';

  if (!final && body.length < MIN_DECIDE) return 'text';

  // Chinese conversation, essentially no Chinese prose: narration, not a reply.
  if (ratio < 0.05 && body.trim().length >= 40) return 'reasoning';
  if (OPENER.test(body.trimStart())) return 'reasoning';
  if (metaStrength(body) >= 2) return 'reasoning';
  if (priorReasoning) return 'reasoning';
  return 'text';
}

/** Whether the latest user input is Chinese enough to arm the guard. */
export function conversationIsCjk(messages) {
  const list = Array.isArray(messages) ? messages : [];
  for (let i = list.length - 1; i >= 0; i -= 1) {
    const message = list[i];
    if (!message || message.role !== 'user') continue;
    const content = message.content;
    let text = '';
    if (typeof content === 'string') text = content;
    else if (Array.isArray(content)) {
      text = content
        .filter((part) => part && part.type === 'text' && typeof part.text === 'string')
        .map((part) => part.text)
        .join('\n');
    }
    if (!text.trim()) continue;
    // System reminders are appended as user messages and carry no prose signal.
    const withoutReminders = text.replace(/<system-reminder>[\s\S]*?<\/system-reminder>/g, '');
    const probe = withoutReminders.trim();
    // A turn that carries nothing but reminders belongs to the previous real
    // input, so keep walking back to the last message that said something.
    if (!probe) continue;
    return cjkRatio(probe) >= 0.25;
  }
  return false;
}

/**
 * Moves unmarked reasoning spans out of the answer channel.
 *
 * One upstream chunk in, at most one buffered block held back until its type is
 * settled. A rewritten block keeps its original index; only its block-start type,
 * its deltas' kind and its block-end payload change. `replayState` is dropped
 * once anything was rewritten, because the envelope aligns to block positions.
 */
export async function* salvageNakedReasoning(s, {
  mode = 'sanitize',
  onArtifact,
  provider = '',
  model = '',
  conversationCjk = false,
  minChars = MIN_DECIDE,
} = {}) {
  if (mode === 'disabled' || !conversationCjk) {
    for await (const c of s) yield c;
    return;
  }

  const rewrite = mode === 'sanitize';
  const decideAt = Math.max(MIN_DECIDE, Number.isFinite(minChars) ? minChars : MIN_DECIDE);

  // One text block in flight: its withheld block-start, the text held back until
  // the channel is decided, and the accumulated text of a rewritten block.
  let hold = null;
  let channel = null;
  let index;
  let priorReasoning = false;
  let rewritten = false;

  const report = (sample) => {
    onArtifact?.({
      mode,
      detected: 1,
      removed: 0,
      sample,
      provider,
      model,
      type: 'naked-reasoning',
    });
  };

  // Opens the held block on the channel the verdict picked and releases the text
  // buffered so far. In audit mode a `reasoning` verdict only reports: the block
  // keeps its original text channel and payload.
  const decide = (out, force) => {
    if (!hold || hold.kind) return;
    const verdict = classifyNakedText(hold.text, {
      conversationCjk: true,
      priorReasoning,
      final: force === true,
    });
    if (verdict === 'reasoning') {
      report(hold.text.slice(0, 160));
      if (rewrite) {
        rewritten = true;
        priorReasoning = true;
        hold.kind = 'reasoning';
        out.push({ type: 'block-start', index: hold.start.index, blockType: 'reasoning' });
        hold.emitted = hold.text;
        if (hold.text) out.push({ type: 'reasoning-delta', index: hold.start.index, text: hold.text });
        hold.text = '';
        return;
      }
    }
    hold.kind = 'text';
    out.push(hold.start);
    if (hold.text) out.push({ type: 'text-delta', index: hold.start.index, text: hold.text });
    hold.text = '';
  };

  // A block still held when the next block or the finish arrives has no more
  // deltas coming: decide it, and close it only if this stage rewrote it (the
  // upstream block-end is the right closer otherwise).
  const flushHold = (out) => {
    if (!hold) return;
    decide(out, true);
    if (hold.kind === 'reasoning') {
      out.push({ type: 'block-end', index: hold.start.index, block: { type: 'reasoning', text: hold.emitted } });
    }
    hold = null;
  };

  for await (const c of s) {
    const out = [];

    if (c?.type === 'block-start') {
      flushHold(out);
      if (!c.blockType || c.blockType === 'text') {
        hold = { start: c, text: '', kind: null, emitted: '' };
        channel = 'text';
        index = c.index;
      } else {
        channel = null;
        index = undefined;
        out.push(c);
      }
      if (out.length > 0) yield* out;
      continue;
    }

    if (c?.type === 'text-delta' && typeof c.text === 'string') {
      if (hold) {
        if (hold.kind === null) {
          hold.text += c.text;
          if (hold.text.length >= decideAt) decide(out, false);
        } else if (hold.kind === 'reasoning') {
          // Already rewritten: the rest of the block streams into the new channel.
          hold.emitted += c.text;
          if (c.text) out.push({ type: 'reasoning-delta', index: hold.start.index, text: c.text });
        } else {
          // Handed back to the answer channel: forward exactly as received.
          out.push(c);
        }
        if (out.length > 0) yield* out;
        continue;
      }
      if (channel === 'reasoning') out.push({ type: 'reasoning-delta', index, text: c.text });
      else out.push(c);
      if (out.length > 0) yield* out;
      continue;
    }

    if (c?.type === 'reasoning-delta' || c?.type === 'tool-call-delta') {
      flushHold(out);
      out.push(c);
      if (out.length > 0) yield* out;
      continue;
    }

    if (c?.type === 'block-end') {
      if (hold && hold.start.index === c.index) {
        const held = hold;
        decide(out, true);
        if (held.kind === 'reasoning') {
          // Rewritten: the upstream payload still describes a text block.
          out.push({ type: 'block-end', index: held.start.index, block: { type: 'reasoning', text: held.emitted } });
        } else {
          out.push(c);
        }
        hold = null;
      } else {
        out.push(c);
      }
      channel = null;
      index = undefined;
      if (out.length > 0) yield* out;
      continue;
    }

    if (c?.type === 'finish') {
      flushHold(out);
      if (rewritten && c.replayState !== undefined) {
        const rest = { ...c };
        delete rest.replayState;
        out.push(rest);
      } else {
        out.push(c);
      }
      channel = null;
      index = undefined;
      if (out.length > 0) yield* out;
      continue;
    }

    flushHold(out);
    out.push(c);
    if (out.length > 0) yield* out;
  }

  const tail = [];
  flushHold(tail);
  if (tail.length > 0) yield* tail;
}
