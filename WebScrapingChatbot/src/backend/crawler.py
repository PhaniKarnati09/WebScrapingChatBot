# crawler.py
from playwright.async_api import async_playwright
from urllib.parse import urljoin, urlparse
import tldextract

MAX_PAGES = 100

def is_internal_link(href, domain):
    if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
        return False
    parsed = urlparse(href)
    return parsed.netloc == '' or tldextract.extract(href).top_domain_under_public_suffix == domain

async def extract_page_info(page):
    return await page.evaluate("""() => {
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        let node, text = '';
        while (node = walker.nextNode()) {
            const style = window.getComputedStyle(node.parentElement);
            if (style.display !== 'none' && style.visibility !== 'hidden' && parseFloat(style.opacity) > 0) {
                text += node.nodeValue.trim() + ' ';
            }
        }
        return { text: text.trim() };
    }""")

async def crawl_and_extract(url, max_pages=MAX_PAGES):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        visited = set()
        to_visit = [url]
        results = {}
        domain = tldextract.extract(url).top_domain_under_public_suffix

        while to_visit and len(visited) < max_pages:
            current_url = to_visit.pop(0)
            if current_url in visited:
                continue
            try:
                await page.goto(current_url, timeout=60000)
                await page.wait_for_load_state("networkidle")
                page_info = await extract_page_info(page)
                results[current_url] = page_info
                visited.add(current_url)

                hrefs = await page.eval_on_selector_all("a", "els => els.map(e => e.href)")
                for href in hrefs:
                    if is_internal_link(href, domain):
                        abs_url = urljoin(current_url, href)
                        if abs_url not in visited and abs_url not in to_visit:
                            to_visit.append(abs_url)
            except Exception as e:
                print(f"Error crawling {current_url}: {e}")
        await browser.close()
        return results
