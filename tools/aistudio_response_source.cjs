// Read the response's own Copy-as-Markdown action. No prompt is sent or edited.
// AI Studio renders inline KaTeX as both MathML and HTML inside a <pre>;
// innerText duplicates symbols and inserts paragraph-like newlines.
const fs = require('node:fs');
const crypto = require('node:crypto');
const implementationHash = crypto.createHash('sha256').update(fs.readFileSync(__filename)).digest('hex');

async function copyAistudioMarkdown(page) {
  const response = page.locator('ms-chat-turn:not(.thought-activity-host) .chat-turn-container.model ms-prompt-chunk');
  if (await response.count() !== 1) throw Error('Expected exactly one final AI Studio response');
  if (await page.getByRole('button', {name: 'Stop', exact: true}).isVisible())
    throw Error('Cannot copy an unfinished response');
  const renderedText = (await response.innerText()).trim();
  const mathNodes = await response.locator('ms-katex').count();
  await page.bringToFront();
  await page.evaluate(() => {
    if (window.__ntlResponseCopy) throw Error('Response copy already active');
    const state = {text: null, originalWriteText: navigator.clipboard.writeText};
    state.handler = event => {
      const active = document.activeElement;
      state.text = event.clipboardData?.getData('text/plain') || (
        active && ['TEXTAREA', 'INPUT'].includes(active.tagName)
          ? active.value.slice(active.selectionStart, active.selectionEnd)
          : window.getSelection().toString()
      );
      // Capture only this action's selected response; leave the OS clipboard alone.
      event.preventDefault();
    };
    window.__ntlResponseCopy = state;
    document.addEventListener('copy', state.handler);
    navigator.clipboard.writeText = async text => { state.text = String(text); };
  });
  try {
    await page.locator('ms-chat-turn').last()
      .getByRole('button', {name: 'Open options', exact: true}).evaluate(button => button.click());
    await page.getByRole('menuitem', {name: 'Copy as markdown', exact: false}).click({timeout: 5000});
    await page.waitForFunction(() => window.__ntlResponseCopy.text !== null, {}, {timeout: 5000});
    const text = (await page.evaluate(() => window.__ntlResponseCopy.text)).trim();
    if (!text || !renderedText) throw Error('Empty source or rendered response');
    return {
      text,
      evidence: {
        method: 'aistudio_copy_as_markdown_v1',
        implementation_sha256: implementationHash,
        rendered_text: renderedText,
        source_sha256: crypto.createHash('sha256').update(text).digest('hex'),
        math_nodes: mathNodes,
        captured_at: new Date().toISOString(),
        text_rewritten: false,
        system_clipboard_changed: false,
      },
    };
  } finally {
    await page.evaluate(() => {
      const state = window.__ntlResponseCopy;
      if (!state) return;
      document.removeEventListener('copy', state.handler);
      navigator.clipboard.writeText = state.originalWriteText;
      delete window.__ntlResponseCopy;
    });
    await page.keyboard.press('Escape');
  }
}

module.exports = {copyAistudioMarkdown};
