import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import concurrent.futures # Library for multi-threading

# --- FUNCTION 1: GET LINKS FROM CATEGORY PAGES ---
def get_links_from_category(category_url, pages_to_crawl=5):
    all_links = []
    print(f"--- Scanning links from: {category_url} ---")
    
    for page in range(1, pages_to_crawl + 1):
        # Generate pagination links: vnexpress.net/khoa-hoc-p2, p3...
        if page == 1:
            url = category_url
        else:
            url = f"{category_url}-p{page}"
            
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find tags containing links
            articles = soup.find_all('h3', class_='title-news')
            
            for article in articles:
                a_tag = article.find('a')
                if a_tag and 'href' in a_tag.attrs:
                    link = a_tag['href']
                    # Filter out garbage (keep html, skip video/podcast)
                    if '.html' in link and 'video' not in link and 'podcast' not in link:
                        all_links.append(link)
                        
            print(f"-> Finished scanning page {page} (Found {len(all_links)} links so far)")
            
        except Exception as e:
            print(f"Error scanning page {page}: {e}")
            
    # Remove duplicate links using set
    return list(set(all_links))

# --- FUNCTION 2: GET CONTENT OF A SINGLE ARTICLE (WORKER) ---
def crawl_one_article(url):
    try:
        # Sleep briefly to reduce server load
        time.sleep(random.uniform(0.1, 0.5))
        
        response = requests.get(url, timeout=10)
        if response.status_code != 200: return None
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Get Title
        title = soup.find('h1', class_='title-detail')
        title = title.text.strip() if title else ""
        
        # Get Content
        content_tags = soup.find_all('p', class_='Normal')
        content = " ".join([p.text.strip() for p in content_tags])
        
        # Validation: Skip if content is too short or title is missing
        if len(content) < 100 or not title: return None
        
        return {'link': url, 'title': title, 'content': content}
        
    except:
        return None

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. Collect Link List first (Preparation Step)
    # We need to scan multiple pages to get enough articles
    categories = [
        ("https://vnexpress.net/khoa-hoc", 20),   # Science: 20 pages
        ("https://vnexpress.net/so-hoa", 20),     # Digital/Tech: 20 pages
        ("https://vnexpress.net/giao-duc", 10),   # Education: 10 pages
        ("https://vnexpress.net/suc-khoe", 10)    # Health: 10 pages
    ]
    
    full_links = []
    for cat_url, pages in categories:
        links = get_links_from_category(cat_url, pages_to_crawl=pages)
        full_links.extend(links)
        
    # Remove duplicates one last time
    full_links = list(set(full_links))
    print(f"\n>>> TOTAL LINKS FOUND: {len(full_links)}. STARTING CONTENT DOWNLOAD...")
    
    # 2. Multi-threading Execution (Speed-up Step)
    # max_workers=10 means 10 threads running simultaneously
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        # Map each link to the crawl function
        futures = list(executor.map(crawl_one_article, full_links))
        
        # Collect valid results
        for item in futures:
            if item:
                results.append(item)
                if len(results) % 50 == 0:
                    print(f"Downloaded: {len(results)} articles...")

    # 3. Save results to CSV
    df = pd.DataFrame(results)
    
    # Limit to exactly 1000 articles if we fetched more
    if len(df) > 1000:
        df = df.head(1000)
        
    output_file = 'vnexpress_1000.csv'
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f"\nCOMPLETED! Saved {len(df)} articles to '{output_file}'")