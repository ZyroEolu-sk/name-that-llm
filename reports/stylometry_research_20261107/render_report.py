"""Render formulas to self-contained SVG HTML and export a printable PDF."""
from pathlib import Path
import hashlib
import json
from playwright.sync_api import sync_playwright

OUT=Path(__file__).resolve().parent
source=OUT/'estilometria_source.html'
target=OUT/'estilometria.html'
pdf=OUT/'estilometria.pdf'
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
    page=browser.new_page(ignore_https_errors=True,viewport={'width':1360,'height':1100},device_scale_factor=1)
    page.goto(source.as_uri(),wait_until='networkidle',timeout=45000)
    page.wait_for_function("window.MathJax && MathJax.startup && MathJax.version",timeout=45000)
    page.evaluate("async () => { await MathJax.startup.promise; await MathJax.typesetPromise(); }")
    math=page.evaluate("""() => ({
        version:MathJax.version,
        expressions:document.querySelectorAll('mjx-container[jax="SVG"]').length,
        display:document.querySelectorAll('.equation mjx-container').length,
        errors:[...document.querySelectorAll('[data-mml-node="merror"]')].map(e=>e.textContent),
        overflows:[...document.querySelectorAll('.equation')].filter(e=>e.scrollWidth>e.clientWidth+3).map(e=>e.textContent)
    })""")
    assert not math['errors'],math
    assert math['display']==22,math
    assert not math['overflows'],math
    # Embed the already-rendered formulas; eliminate all script/network dependencies.
    page.evaluate("document.querySelectorAll('script').forEach(e=>e.remove())")
    standalone=page.content()
    target.write_text(standalone,encoding='utf-8')
    page.screenshot(path=str(OUT/'preview_cover.png'))
    page.locator('#scoring h2').scroll_into_view_if_needed()
    page.screenshot(path=str(OUT/'preview_scoring.png'))
    page.locator('#project h2').scroll_into_view_if_needed()
    page.screenshot(path=str(OUT/'preview_results.png'))
    page.pdf(path=str(pdf),format='A4',print_background=True,prefer_css_page_size=True,
             display_header_footer=True,header_template='<span></span>',
             footer_template='<div style="width:100%;text-align:center;font-size:8px;color:#607080;">Estilometría · Name That LLM · <span class="pageNumber"></span> / <span class="totalPages"></span></div>')
    # The standalone copy must render without accessing the network.
    offline=browser.new_page(viewport={'width':1360,'height':1100})
    offline.route('http://**/*',lambda route:route.abort())
    offline.route('https://**/*',lambda route:route.abort())
    offline.goto(target.as_uri(),wait_until='load')
    assert offline.locator('mjx-container[jax="SVG"]').count()==math['expressions']
    assert offline.locator('script[src]').count()==0
    assert offline.locator('[data-mml-node="merror"]').count()==0
    browser.close()
validation={'mathjax':math,'standalone_html_network_dependencies':0,
    'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
    'html_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
    'files':{'pdf':pdf.name,'html':target.name,'source_html':source.name}}
(OUT/'render_validation.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(validation,indent=2,ensure_ascii=False))
