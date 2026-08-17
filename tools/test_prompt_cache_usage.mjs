#!/usr/bin/env node
/**
 * 验证本地 prompt cache / billed input 行为。
 *
 * 用法：
 *   node tools/test_prompt_cache_usage.mjs \
 *     --base-url http://127.0.0.1:8990 \
 *     --api-key sk-cz \
 *     --require-credit-usage true \
 *     --min-credit-savings 0.6
 */

const DEFAULT_BASE_URL = 'http://127.0.0.1:8990';
const DEFAULT_API_KEY = 'sk-cz';
const DEFAULT_MODEL = 'claude-sonnet-4-5';
const DEFAULT_TIMEOUT_MS = 300_000;

function parseArgs(argv) {
  const args = {
    baseUrl: DEFAULT_BASE_URL,
    apiKey: DEFAULT_API_KEY,
    model: DEFAULT_MODEL,
    timeoutMs: DEFAULT_TIMEOUT_MS,
    stream: false,
    creditProbe: true,
    requireCreditUsage: false,
    minCreditSavings: null,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const key = argv[i];
    const value = argv[i + 1];

    if (key === '--base-url' && value) {
      args.baseUrl = value;
      i += 1;
    } else if (key === '--api-key' && value) {
      args.apiKey = value;
      i += 1;
    } else if (key === '--model' && value) {
      args.model = value;
      i += 1;
    } else if (key === '--timeout' && value) {
      args.timeoutMs = Number(value) * 1000;
      i += 1;
    } else if (key === '--stream' && value) {
      args.stream = value === 'true' || value === '1';
      i += 1;
    } else if (key === '--credit-probe' && value) {
      args.creditProbe = value === 'true' || value === '1';
      i += 1;
    } else if (key === '--require-credit-usage' && value) {
      args.requireCreditUsage = value === 'true' || value === '1';
      i += 1;
    } else if (key === '--min-credit-savings' && value) {
      const minCreditSavings = Number(value);
      if (!Number.isFinite(minCreditSavings) || minCreditSavings < 0 || minCreditSavings > 1) {
        throw new Error('--min-credit-savings 必须在 0 到 1 之间');
      }
      args.minCreditSavings = minCreditSavings;
      i += 1;
    }
  }

  return args;
}

function buildSystemText() {
  // Sonnet/Haiku 4.5 and Opus 4.x require at least 4096 cacheable input tokens.
  return "You are Claude Code, Anthropic's official CLI for Claude. " + 'cacheable prompt chunk '.repeat(1536);
}

function buildTurnPayloads(model, stream) {
  const systemBlock = {
    type: 'text',
    cache_control: { type: 'ephemeral' },
    text: buildSystemText(),
  };

  return [
    {
      model,
      stream,
      max_tokens: 64,
      system: [systemBlock],
      messages: [
        { role: 'user', content: '请只回复 ok' },
      ],
    },
    {
      model,
      stream,
      max_tokens: 64,
      system: [systemBlock],
      messages: [
        { role: 'user', content: '请只回复 ok' },
        { role: 'assistant', content: 'ok' },
        { role: 'user', content: '继续，只回复 ok' },
      ],
    },
    {
      model,
      stream,
      max_tokens: 64,
      system: [systemBlock],
      messages: [
        { role: 'user', content: '请只回复 ok' },
        { role: 'assistant', content: 'ok' },
        { role: 'user', content: '继续，只回复 ok' },
        { role: 'assistant', content: 'ok' },
        { role: 'user', content: '再继续，只回复 ok' },
      ],
    },
  ];
}

function buildCreditProbePayload(model, stream) {
  // The nonce is inside the cache-controlled block, so the first probe cannot
  // reuse a prior benchmark run's cache entry. Its immediate duplicate is the
  // corresponding warm request with identical upstream request bytes.
  const nonce = `${Date.now()}-${process.pid}-${Math.random().toString(36).slice(2)}`;
  return {
    model,
    stream,
    max_tokens: 64,
    system: [{
      type: 'text',
      cache_control: { type: 'ephemeral' },
      text: `${buildSystemText()}\nCredit cache probe nonce: ${nonce}`,
    }],
    messages: [
      { role: 'user', content: '请只回复 ok' },
    ],
  };
}

function buildHeaders(apiKey) {
  return {
    'content-type': 'application/json',
    'x-api-key': apiKey,
    'anthropic-version': '2023-06-01',
  };
}

async function parseJsonResponse(response) {
  const text = await response.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error(`响应不是合法 JSON: ${text.slice(0, 500)}`);
  }

  const firstBlock = Array.isArray(data.content) ? data.content[0] : null;
  return {
    statusCode: response.status,
    usageStart: null,
    usageDelta: null,
    usage: data.usage || {},
    responseText:
      firstBlock && typeof firstBlock === 'object' && firstBlock !== null
        ? firstBlock.text || ''
        : '',
  };
}

function parseSseChunks(rawText) {
  const blocks = rawText.split(/\n\n+/).map((block) => block.trim()).filter(Boolean);
  const events = [];

  for (const block of blocks) {
    const lines = block.split('\n');
    let eventName = 'message';
    const dataLines = [];

    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice('event:'.length).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice('data:'.length).trim());
      }
    }

    if (eventName === 'ping' || dataLines.length === 0) {
      continue;
    }

    const dataText = dataLines.join('\n');
    try {
      events.push({ event: eventName, data: JSON.parse(dataText) });
    } catch {
      throw new Error(`SSE data 不是合法 JSON: ${dataText.slice(0, 500)}`);
    }
  }

  return events;
}

function buildStreamResult(response, rawText) {
  const events = parseSseChunks(rawText);
  const usageStart = events.find((e) => e.event === 'message_start')?.data?.message?.usage || null;
  const usageDelta = events.find((e) => e.event === 'message_delta')?.data?.usage || null;
  const usage = usageDelta || usageStart || {};

  const responseText = events
    .filter((e) => e.event === 'content_block_delta' && e.data?.delta?.type === 'text_delta')
    .map((e) => e.data?.delta?.text || '')
    .join('');

  return {
    statusCode: response.status,
    usageStart,
    usageDelta,
    usage,
    responseText,
  };
}

async function sendRequest(baseUrl, apiKey, payload, timeoutMs) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${baseUrl.replace(/\/$/, '')}/v1/messages`, {
      method: 'POST',
      headers: buildHeaders(apiKey),
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (payload.stream) {
      const rawText = await response.text();
      return buildStreamResult(response, rawText);
    }

    return await parseJsonResponse(response);
  } catch (error) {
    const cause = error && typeof error === 'object' ? error.cause : undefined;
    const causeMessage = cause && typeof cause === 'object' && 'message' in cause
      ? cause.message
      : '';
    const code = cause && typeof cause === 'object' && 'code' in cause
      ? cause.code
      : '';
    const detail = [error?.message, code, causeMessage].filter(Boolean).join(' | ');
    throw new Error(detail || '请求失败');
  } finally {
    clearTimeout(timeout);
  }
}

async function trySendWithFallback(baseUrl, apiKey, payload, timeoutMs) {
  const candidates = [baseUrl];

  if (baseUrl.includes('127.0.0.1')) {
    candidates.push(baseUrl.replace('127.0.0.1', 'localhost'));
  } else if (baseUrl.includes('localhost')) {
    candidates.push(baseUrl.replace('localhost', '127.0.0.1'));
  }

  let lastError;
  for (const candidate of [...new Set(candidates)]) {
    try {
      return await sendRequest(candidate, apiKey, payload, timeoutMs);
    } catch (error) {
      lastError = new Error(`${candidate}: ${error.message}`);
    }
  }

  throw lastError;
}

function printTurnResult(result) {
  const usage = result.usage || {};
  const input = Number(usage.input_tokens || 0);
  const output = Number(usage.output_tokens || 0);
  const creation = Number(usage.cache_creation_input_tokens || 0);
  const read = Number(usage.cache_read_input_tokens || 0);
  const creditUsage = Number(usage.credit_usage);

  console.log(
    JSON.stringify(
      {
        turn: result.turn,
        credit_probe: result.credit_probe || null,
        stream: result.stream,
        status: result.statusCode,
        usage_start: result.usageStart,
        usage_delta: result.usageDelta,
        usage,
        derived: {
          input_plus_read: input + read,
          input_plus_creation: input + creation,
          billed_input: input,
          output_tokens: output,
          cache_creation: creation,
          cache_read: read,
          credit_usage: Number.isFinite(creditUsage) ? creditUsage : null,
        },
        text: result.responseText,
      },
      null,
      2,
    ),
  );
}

function summarize(results, args) {
  console.log('\n=== Summary ===');

  if (results.length < 3) {
    console.log('结果不足，无法验证三轮行为');
    return 1;
  }

  const [u1, u2, u3, coldProbeUsage, warmProbeUsage] = results.map((r) => r.usage || {});

  const c1 = Number(u1.cache_creation_input_tokens || 0);
  const r1 = Number(u1.cache_read_input_tokens || 0);
  const i1 = Number(u1.input_tokens || 0);
  const o1 = Number(u1.output_tokens || 0);

  const c2 = Number(u2.cache_creation_input_tokens || 0);
  const r2 = Number(u2.cache_read_input_tokens || 0);
  const i2 = Number(u2.input_tokens || 0);
  const o2 = Number(u2.output_tokens || 0);

  const c3 = Number(u3.cache_creation_input_tokens || 0);
  const r3 = Number(u3.cache_read_input_tokens || 0);
  const i3 = Number(u3.input_tokens || 0);
  const o3 = Number(u3.output_tokens || 0);
  const coldProbeCredit = Number(coldProbeUsage?.credit_usage);
  const warmProbeCredit = Number(warmProbeUsage?.credit_usage);

  const checks = [
    [c1 > 0, `turn1 creation > 0: ${c1}`],
    [r1 === 0, `turn1 read == 0: ${r1}`],
    [r2 > 0, `turn2 read > 0: ${r2}`],
    [r3 > r2, `turn3 read > turn2 read: ${r3} > ${r2}`],
    [i2 >= 0 && i3 >= 0, `billed input non-negative: turn2=${i2}, turn3=${i3}`],
  ];

  const hasCreditPair = Number.isFinite(coldProbeCredit) && Number.isFinite(warmProbeCredit);
  if (hasCreditPair) {
    const creditSavings = 1 - warmProbeCredit / coldProbeCredit;
    console.log(`actual credit usage: cold=${coldProbeCredit}, warm=${warmProbeCredit}, savings=${(creditSavings * 100).toFixed(2)}%`);
    if (args.minCreditSavings !== null) {
      checks.push([
        creditSavings >= args.minCreditSavings,
        `actual credit savings >= ${args.minCreditSavings * 100}%: ${(creditSavings * 100).toFixed(2)}%`,
      ]);
    }
  } else {
    const message = 'credit_usage unavailable; cache_* fields are local diagnostics, not proof of upstream savings';
    console.log(message);
    if (args.requireCreditUsage) {
      checks.push([false, message]);
    }
  }

  for (const [ok, message] of checks) {
    console.log(`[${ok ? 'PASS' : 'FAIL'}] ${message}`);
  }

  console.log('\n=== Derived metrics ===');
  console.log(`mode: stream=${results[0].stream}`);
  console.log(`turn1: input=${i1}, output=${o1}, creation=${c1}, read=${r1}, input+read=${i1 + r1}, input+creation=${i1 + c1}`);
  console.log(`turn2: input=${i2}, output=${o2}, creation=${c2}, read=${r2}, input+read=${i2 + r2}, input+creation=${i2 + c2}`);
  console.log(`turn3: input=${i3}, output=${o3}, creation=${c3}, read=${r3}, input+read=${i3 + r3}, input+creation=${i3 + c3}`);
  console.log(`delta input turn2-turn1=${i2 - i1}`);
  console.log(`delta input turn3-turn2=${i3 - i2}`);
  console.log(`delta output turn2-turn1=${o2 - o1}`);
  console.log(`delta output turn3-turn2=${o3 - o2}`);
  console.log(`delta read turn2-turn1=${r2 - r1}`);
  console.log(`delta read turn3-turn2=${r3 - r2}`);
  if (hasCreditPair) {
    console.log(`credit warm/cold ratio (turn5/turn4)=${(warmProbeCredit / coldProbeCredit).toFixed(4)}`);
  }

  const wobble = Math.abs(c1 - r2);
  console.log(`system cache wobble |turn1 creation - turn2 read| = ${wobble}`);

  return checks.some(([ok]) => !ok) ? 1 : 0;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const payloads = buildTurnPayloads(args.model, args.stream);
  const results = [];

  for (let i = 0; i < payloads.length; i += 1) {
    const turn = i + 1;
    try {
      const result = await trySendWithFallback(
        args.baseUrl,
        args.apiKey,
        payloads[i],
        args.timeoutMs,
      );
      result.turn = turn;
      result.stream = args.stream;
      results.push(result);
      printTurnResult(result);
    } catch (error) {
      console.error(`[ERROR] turn${turn} 请求失败: ${error.message}`);
      process.exit(1);
    }
  }

  if (args.creditProbe && results.length === payloads.length) {
    const probePayload = buildCreditProbePayload(args.model, args.stream);
    for (const phase of ['cold', 'warm']) {
      try {
        const result = await trySendWithFallback(
          args.baseUrl,
          args.apiKey,
          probePayload,
          args.timeoutMs,
        );
        result.turn = results.length + 1;
        result.stream = args.stream;
        result.credit_probe = phase;
        results.push(result);
        printTurnResult(result);
      } catch (error) {
        console.error(`[ERROR] credit ${phase} probe 请求失败: ${error.message}`);
        break;
      }
    }
  }

  process.exit(summarize(results, args));
}

main();
