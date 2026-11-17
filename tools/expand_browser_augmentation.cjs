// Collect only the v006 declared requests using existing public web interfaces.
// No private endpoints, token extraction, purchases or automatic uncertain retries.
const fs = require('node:fs'), path = require('node:path'), crypto = require('node:crypto');
const {execFile} = require('node:child_process');
const {promisify} = require('node:util');
const {MODELS, adapter, problems, parseCSV} = require('./generate_browser_batch.cjs');
const {genspark, kimi} = require('./collect_augmentation_pilot.cjs');
const {reviewedPending, reviewedBlock} = require('./reviewed_pending.cjs');
const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'data/augmentation/pilot_v006_six_areas');
const PYTHON = '/home/sheng/venvs/ml/bin/python';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const exec = promisify(execFile);
const digest = text => crypto.createHash('sha256').update(text.replace(/\s+/gu, ' ').trim().toLowerCase()).digest('hex');
const now = () => new Date().toISOString();
function save(file, value) {
  const temp = file + '.' + process.pid + '.tmp';
  fs.writeFileSync(temp, JSON.stringify(value, null, 2) + '\n');
  fs.renameSync(temp, file);
}
function file(kind, id) { return path.join(OUT, kind, id + '.json'); }
async function exportRows() {
  await exec(PYTHON, ['-B', '-m', 'tools.expand_augmentation', 'status'], {cwd: ROOT, maxBuffer: 2 * 1024 * 1024});
}
function known() {
  const files = ['data/train.csv', 'data/test.csv', 'data/augmentation/train_extra_astra_experimental.csv'];
  for (const dir of fs.readdirSync(path.join(ROOT, 'data/augmentation')))
    if (dir.startsWith('pilot_')) files.push('data/augmentation/' + dir + '/samples.csv');
  for (const dir of fs.readdirSync(path.join(ROOT, 'data/generated')))
    files.push('data/generated/' + dir + '/train.csv');
  const hashes = new Set();
  for (const relative of files) {
    const p = path.join(ROOT, relative);
    if (fs.existsSync(p)) for (const row of parseCSV(fs.readFileSync(p, 'utf8'))) hashes.add(digest(row.text));
  }
  return hashes;
}
function configuredAdapter(page, model) {
  const a = model === 'gemini-3.7-flash' ? genspark(page) :
            model === 'kimi-k3' ? kimi(page) : adapter(page, model);
  const prepare = a.prepare;
  a.prepare = async () => {
    const settings = await prepare();
    settings.requested_reasoning_effort = 'low';
    if (MODELS[model]?.site === 'aistudio') {
      const control = page.getByRole('combobox', {name: 'Thinking Level', exact: true});
      let observed = (await control.innerText()).trim();
      if (observed !== 'Low') {
        await control.click();
        await sleep(350);
        const low = page.getByRole('option', {name: 'Low', exact: true});
        if (await low.isVisible()) await low.click();
        else await page.keyboard.press('Escape');
        // Selecting an option is asynchronous; an open combobox includes ALL
        // menu options in innerText and is not evidence of the selected level.
        await sleep(500);
        for (let i = 0; i < 40; i++) {
          observed = (await control.innerText()).trim();
          if (await control.getAttribute('aria-expanded') === 'false' && ['Minimal','Low','Medium','High'].includes(observed)) break;
          await sleep(100);
        }
        if (await control.getAttribute('aria-expanded') !== 'false') throw Error('Thinking selector did not close; setting remains ambiguous.');
      }
      if (!['Minimal', 'Low', 'Medium', 'High'].includes(observed)) throw Error('Ambiguous thinking selection: ' + observed);
      settings.thinking_level = observed;
      settings.low_control_selected = observed === 'Low';
    } else {
      settings.reasoning_limit = 'No numeric backend reasoning budget exposed by this interface.';
    }
    return settings;
  };
  return a;
}
async function main() {
  const plan = JSON.parse(fs.readFileSync(path.join(OUT, 'plan.json')));
  const selected = process.argv.slice(2);
  const models = selected.length ? selected : plan.models.filter(m => plan.jobs.find(j => j.model === m).route.endsWith('-browser'));
  if (models.some(m => !MODELS[m] && !['gemini-3.7-flash', 'kimi-k3'].includes(m))) throw Error('Invalid browser model.');
  const lock = path.join(OUT, '.browser.' + models.join('_') + '.runner.lock');
  fs.writeFileSync(lock, JSON.stringify({pid: process.pid, started_at: now()}), {flag: 'wx'});
  let browser;
  try {
    const {chromium} = require(process.env.PLAYWRIGHT_MODULE || '/home/sheng/.local/share/gemini-browser-pilot/node_modules/playwright');
    browser = await chromium.connectOverCDP('http://127.0.0.1:9227', {timeout: 20000});
    const context = browser.contexts()[0], seen = known();
    await Promise.all(models.map(async model => {
      const jobs = plan.jobs.filter(j => j.model === model);
      const reviewed = reviewedPending(OUT, model);
      const pending = jobs.filter(j => fs.existsSync(file('requests', j.id)) && !fs.existsSync(file('responses', j.id)) && !reviewed.has(j.id));
      if (pending.length) {
        console.error(model, 'has uncertain pending calls; inspect before resume:', pending.map(j => j.id));
        return;
      }
      if (fs.existsSync(file('blocked', model)) && !reviewedBlock(OUT, model)) { console.log('Already blocked:', model); return; }
      const page = await context.newPage();
      page.setDefaultTimeout(15000);
      for (const job of jobs) {
        if (fs.existsSync(file('responses', job.id))) continue;
        if (fs.existsSync(file('requests', job.id))) {
          if (!reviewed.has(job.id)) throw Error('Unreviewed uncertain request: ' + job.id);
          console.log('Preserved uncertain request; skip without resending:', job.id);
          continue;
        }
        const fallback=path.join(ROOT,'data/augmentation/pilot_v006_poe/samples.csv');
        if(fs.existsSync(fallback) && parseCSV(fs.readFileSync(fallback,'utf8')).some(
            r=>r.model===model && r.prompt_id===job.prompt_id)) {
          console.log('Already accepted through fallback:',job.id);
          continue;
        }
        const pendingFallback=path.join(ROOT,'data/augmentation/pilot_v006_poe/requests',job.id+'.json');
        const fallbackOutcome=path.join(ROOT,'data/augmentation/pilot_v006_poe/responses',job.id+'.json');
        if(fs.existsSync(pendingFallback)&&!fs.existsSync(fallbackOutcome)){
          console.log('Uncertain fallback result; skip without resending:',job.id);
          continue;
        }
        let submitted = false, request;
        const a = configuredAdapter(page, model);
        try {
          const settings = await a.prepare();
          await a.input().fill(job.prompt);
          const selected_model = await a.verify();
          request = {...job, settings, selected_model, interface: job.route,
            requested_at: now(), requested_reasoning_effort: 'low'};
          save(file('requests', job.id), request);
          submitted = true;
          await a.send();
          console.log('Submitted', job.id);
          let text = '', provider_error = null, raw_candidates = [];
          try { text = await a.wait(); }
          catch (error) {
            if (!error.provider_error) throw error;
            provider_error = error.provider_error;
            raw_candidates = error.raw_candidates || [];
          }
          if (!provider_error) { await a.verify(); await a.verifyPrompt(job.prompt); }
          const reasons = provider_error ? ['provider_error: ' + provider_error] : problems(text, seen);
          const label_status = model === 'gemini-3.7-flash' ? 'experimental_platform_selected_model' : 'experimental_ui_selected_model';
          const observed = settings.thinking_level || null;
          const record = {...request, text, text_sha256: digest(text),
            word_count: text ? text.trim().split(/\s+/u).length : 0,
            source_label_status: label_status, label_status,
            observed_reasoning_effort: observed, provider_error, raw_candidates,
            response_capture: a.captureEvidence?.() || null,
            backend_completion_unknown: false, reasons,
            disposition: reasons.length ? 'rejected' : 'accepted',
            conversation_url: page.url(), generated_at: now(),
            identity_limitation: 'Visible exact model selector only; no independent server-returned model identity.'};
          save(file('raw', job.id), record);
          save(file('responses', job.id), record);
          if (record.disposition === 'accepted') seen.add(record.text_sha256);
          console.log(record.disposition, job.id, record.word_count, reasons);
          // Ambiguous Qwen candidates remain rejected; continue other prompts without retrying this cell.
          const stopRoute = provider_error && provider_error !== 'ambiguous_multiple_response_candidates';
          if (stopRoute) save(file('blocked', model), {
            reason: provider_error, failed_id: job.id, backend_completion_unknown: false,
            route: job.route, updated_utc: now()});
          await exportRows();
          if (stopRoute) break;
        } catch (error) {
          save(file('blocked', model), {reason: error.message, submitted,
            pending_id: submitted && !fs.existsSync(file('responses', job.id)) ? job.id : null,
            backend_completion_unknown: submitted && !fs.existsSync(file('responses', job.id)),
            route: job.route, conversation_url: page.url(), updated_utc: now()});
          console.error('Stopped', model, error.message);
          await exportRows();
          break;
        }
        await sleep(2500);
      }
    }));
    await exportRows();
  } finally {
    if (browser) await browser.close();
    fs.unlinkSync(lock);
  }
}
if (require.main === module) main().catch(error => { console.error(error.stack); process.exitCode = 1; });
module.exports = {configuredAdapter};
