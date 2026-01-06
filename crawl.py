import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import concurrent.futures 
import sys

# Code updated by: ngothuthao (Clean Version - No Icons)
# Purpose: Crawl 3000 articles from VnExpress

# --- FUNCTION 1: GET LINKS FROM CATEGORY PAGES ---
def get_links_from_category(category_url, pages_to_crawl=5):
    all_links = []
    print(f"--- Scanning links from: {category_url} ---")
    
    for page in range(1, pages_to_crawl + 1):
        if page == 1:
            url = category_url
        else:
            url = f"{category_url}-p{page}"
            
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            articles = soup.find_all('h3', class_='title-news')
            
            for article in articles:
                a_tag = article.find('a')
                if a_tag and 'href' in a_tag.attrs:
                    link = a_tag['href']
                    if '.html' in link and 'video' not in link and 'podcast' not in link:
                        all_links.append(link)
                        
            if page % 5 == 0:
                print(f"-> Finished scanning page {page} (Found {len(all_links)} links so far)")
            
        except Exception as e:
            print(f"Error scanning page {page}: {e}")
            
    return list(set(all_links))

# --- FUNCTION 2: GET CONTENT OF A SINGLE ARTICLE ---
def crawl_one_article(url):
    try:
        time.sleep(random.uniform(0.1, 0.5))
        
        response = requests.get(url, timeout=10)
        if response.status_code != 200: return None
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        title = soup.find('h1', class_='title-detail')
        title = title.text.strip() if title else ""
        
        content_tags = soup.find_all('p', class_='Normal')
        content = " ".join([p.text.strip() for p in content_tags])
        
        if len(content) < 100 or not title: return None
        
        return {'link': url, 'title': title, 'content': content}
        
    except:
        return None

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Fix encoding (Safety measure)
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass

    print(">>> STARTING CRAWLER FOR NGOTHUTHAO...")
    
    # List of categories (Optimized for 3000 articles)
    categories = [
        ("https://vnexpress.net/thoi-su", 50),      
        ("https://vnexpress.net/the-gioi", 40),     
        ("https://vnexpress.net/kinh-doanh", 40),   
        ("https://vnexpress.net/khoa-hoc", 30),     
        ("https://vnexpress.net/so-hoa", 30),       
        ("https://vnexpress.net/giao-duc", 30),     
        ("https://vnexpress.net/suc-khoe", 30),     
        ("https://vnexpress.net/du-lich", 30)       
    ]
    
    full_links = []
    for cat_url, pages in categories:
        links = get_links_from_category(cat_url, pages_to_crawl=pages)
        full_links.extend(links)
        
    full_links = list(set(full_links))
    print(f"\n>>> TOTAL UNIQUE LINKS FOUND: {len(full_links)}. DOWNLOADING CONTENT NOW...")
    
    results = []
    # Using 15 workers
    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as executor:
        futures = list(executor.map(crawl_one_article, full_links))
        
        for item in futures:
            if item:
                results.append(item)
                if len(results) % 100 == 0:
                    print(f"Downloaded: {len(results)} articles...")
                    
                if len(results) >= 3100:
                    break

    df = pd.DataFrame(results)
    
    if len(df) > 3000:
        df = df.head(3000)
        
    output_file = 'vnexpress_3000.csv'
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f"\nCOMPLETED! Saved {len(df)} articles to '{output_file}'")