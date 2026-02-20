import wikipediaapi
import os
import json

def fetch_wikipedia_category(category_name, wiki_wiki, max_pages=100):
    category = wiki_wiki.page(category_name)
    pages = []
    
    if not category.exists():
        print(f"Category {category_name} does not exist.")
        return pages

    print(f"Fetching pages in {category_name}...")
    for idx, c in enumerate(category.categorymembers.values()):
        if len(pages) >= max_pages:
            break
        if c.ns == wikipediaapi.Namespace.MAIN:
            try:
                text = c.text
                if len(text.split()) > 100:  # Only keep substantial articles
                    pages.append({"title": c.title, "text": text})
                    print(f"Downloaded: {c.title}")
            except Exception as e:
                print(f"Error fetching {c.title}: {e}")
                
    return pages

def main():
    # Setup Wikipedia API with a proper user agent
    user_agent = "EncyclopediaLLM/1.0 (test@example.com)"
    wiki_wiki = wikipediaapi.Wikipedia(
        user_agent=user_agent,
        language='en',
        extract_format=wikipediaapi.ExtractFormat.WIKI
    )
    
    # We will use space exploration as our target encyclopedia topic
    target_category = "Category:Space_exploration"
    
    articles = fetch_wikipedia_category(target_category, wiki_wiki, max_pages=200)
    
    print(f"Total articles fetched: {len(articles)}")
    
    # Save the articles
    os.makedirs("data", exist_ok=True)
    with open("data/encyclopedia_raw.json", "w", encoding='utf-8') as f:
        json.dump(articles, f, indent=4)
        
    # Also write a unified text file format for easy LLM training
    with open("data/encyclopedia.txt", "w", encoding='utf-8') as f:
        for article in articles:
            f.write(f"\n\n=== {article['title']} ===\n\n")
            f.write(article['text'])

if __name__ == "__main__":
    main()
