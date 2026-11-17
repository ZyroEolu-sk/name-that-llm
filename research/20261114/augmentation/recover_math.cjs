// Recapture a known rejected generation from its exact existing UI response.
// No prompt submission; accepted records are never changed.
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {execFileSync} = require('node:child_process');
const ROOT = path.resolve(__dirname, '../../..');
process.chdir(ROOT);
const {chromium} = require(process.env.PLAYWRIGHT_MODULE);
const {copyAistudioMarkdown} = require('../../../tools/aistudio_response_source.cjs');
const {adapter, problems, parseCSV, textHash} = require('../../../tools/generate_browser_batch.cjs');
const model = process.argv[2], id = process.argv[3];
if (!/^gemini-/.test(model) || !id?.startsWith(model + '__')) throw Error('Explicit matching model and ID required');
const directory = 'data/augmentation/pilot_v006_six_areas';
const filename = id + '.json';
const lock = `${directory}/.browser.${model}.runner.lock`;
const sha = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
const save = (file, value) => {
  const temp = file + '.review.tmp';
  fs.writeFileSync(temp, JSON.stringify(value, null, 2) + '\n');
  fs.renameSync(temp, file);
};

(async () => {
  fs.writeFileSync(lock, JSON.stringify({pid: process.pid, reason: 'Recapture review; no send'}), {flag: 'wx'});
  let browser;
  try {
    const responsePath = `${directory}/responses/${filename}`;
    const originalHash = sha(responsePath);
    const old = JSON.parse(fs.readFileSync(responsePath));
    if (old.disposition !== 'rejected' || !old.reasons.every(reason =>
      ['not_single_paragraph', 'word_count_outside_40_250', 'word_count_out_of_range'].includes(reason)))
      throw Error('Not a format-only rejected response');
    const request = JSON.parse(fs.readFileSync(`${directory}/requests/${filename}`));
    if (request.prompt !== old.prompt || request.model !== model) throw Error('Request mismatch');
    browser = await chromium.connectOverCDP('http://127.0.0.1:9227');
    const matches = [];
    for (const page of browser.contexts()[0].pages()) {
      if (!page.url().includes('aistudio.google.com')) continue;
      page.setDefaultTimeout(3000);
      const texts = await page.locator('ms-chat-turn:not(.thought-activity-host) .chat-turn-container.model ms-prompt-chunk').allInnerTexts();
      if (texts.length === 1 && texts[0].trim() === old.text.trim()) matches.push(page);
    }
    if (matches.length !== 1) throw Error('Expected exactly one recorded generation; found ' + matches.length);
    const page = matches[0], check = adapter(page, model);
    await check.verify();
    await check.verifyPrompt(request.prompt);
    const copied = await copyAistudioMarkdown(page);
    const repeated = await copyAistudioMarkdown(page);
    if (copied.evidence.rendered_text !== old.text.trim() || copied.text !== repeated.text)
      throw Error('Response changed while reviewing');
    const known = new Set();
    const files = ['data/train.csv', 'data/test.csv'];
    for (const directory of fs.readdirSync('data/augmentation')) {
      const file = `data/augmentation/${directory}/samples.csv`;
      if (fs.existsSync(file)) files.push(file);
    }
    for (const file of files)
      for (const row of parseCSV(fs.readFileSync(file, 'utf8'))) known.add(textHash(row.text));
    const reasons = problems(copied.text, known);
    if (reasons.length) throw Error('Source still fails original validation: ' + JSON.stringify(reasons));
    if (sha(responsePath) !== originalHash) throw Error('Original response changed concurrently');
    const now = new Date().toISOString();
    const history = `${directory}/attempt_history/${id}/source_recapture_${now.replace(/[^0-9TZ]/g, '')}`;
    fs.mkdirSync(history, {recursive: true});
    const artifacts = [];
    for (const kind of ['requests', 'responses', 'raw']) {
      const original = `${directory}/${kind}/${filename}`;
      if (!fs.existsSync(original)) continue;
      const archived = `${history}/${kind}.json`;
      fs.copyFileSync(original, archived, fs.constants.COPYFILE_EXCL);
      artifacts.push({original, archived, sha256: sha(original)});
    }
    save(`${history}/archive_manifest.json`, {
      reason: 'Inline math renderer artifacts; exact generation recaptured through UI Copy as markdown',
      utc: now, artifacts, resubmitted: false,
    });
    const record = {
      ...old, text: copied.text, text_sha256: textHash(copied.text),
      word_count: copied.text.split(/\s+/u).length, disposition: 'accepted', reasons: [],
      response_capture: copied.evidence, recovered_at: now,
      recovery_kind: 'source_recapture_same_generation', previous_capture_history: history,
      resubmitted: false,
    };
    save(`${directory}/raw/${filename}`, record);
    save(responsePath, record);
    execFileSync('/home/sheng/venvs/ml/bin/python', ['-B', '-m', 'tools.expand_augmentation', 'status'], {stdio: 'ignore'});
    const review = {
      id, accepted: true, word_count: record.word_count, raw_source_stable: true,
      rendered_text_matched_previous_record: true, old_attempt_preserved: history,
      resubmitted: false, new_generation: false,
    };
    save(`reports/augmentation_resume_20261114/${id}_recovery.json`, review);
    console.log(JSON.stringify(review));
  } finally {
    if (browser) await browser.close();
    fs.unlinkSync(lock);
  }
})().catch(error => { console.error(error.message); process.exitCode = 1; });
