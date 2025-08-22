import requests
import csv
import time
from typing import List, Dict, Any
import random


def fetch_all_ai_tools(base_url: str, start_page: int, end_page: int, per_page: int, output_csv: str) -> None:
    """
    Fetches AI tool data from a paginated API and saves it to a CSV file.

    Args:
        base_url: The base API endpoint URL.
        start_page: The starting page number.
        end_page: The ending page number.
        per_page: Number of items per page.
        output_csv: Path to the output CSV file.
    """
    # Define a list of User-Agent strings to rotate
    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:89.0) Gecko/20100101 Firefox/89.0',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:89.0) Gecko/20100101 Firefox/89.0',
    ]

    # Set common headers
    headers = {
        'User-Agent': random.choice(user_agents),
        'Referer': 'https://www.toolify.ai/',
        'Cookie': 'TOOLIFY_SESSION_ID=IFlYDeZZsumR8kKQBHg2a1YMpUF45pKvkbJjlgFd'
    }
    
    # We need to make one request to get the fieldnames for the CSV header
    # Let's use the first page for this.
    initial_url = f"{base_url}?page={start_page}&per_page={per_page}&direction=desc&order_by=growth"
    
    try:
        print(f"Fetching initial data from {initial_url}...")
        initial_response = requests.get(initial_url, headers=headers)
        initial_response.raise_for_status()
        initial_data = initial_response.json()
        if 'data' not in initial_data or 'data' not in initial_data['data']:
            print(f"Unexpected data structure on initial request: {initial_data}")
            return

        sample_tool = initial_data['data']['data'][0] if initial_data['data']['data'] else {}
        if not sample_tool:
            print("No data found in the initial response to determine CSV fields.")
            return

        fieldnames = list(sample_tool.keys())
        # The 'tags' field is a list, which might be better flattened or handled specially.
        # For simplicity in CSV, we'll convert it to a string.
        if 'tags' in fieldnames:
            fieldnames.remove('tags')
            fieldnames.append('tags') # Ensure 'tags' is at the end

        # Write initial data
        with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for tool in initial_data['data']['data']:
                # Convert tags list to a comma-separated string
                if 'tags' in tool:
                    tool['tags'] = ', '.join(tool['tags'])
                writer.writerow(tool)

        print(f"Initial data fetched successfully. Fieldnames: {fieldnames}")

    except requests.exceptions.RequestException as e:
        print(f"Error fetching initial data: {e}")
        print(f"Response content (if any): {getattr(e.response, 'text', 'N/A')}")
        return

    # Fetch remaining pages
    for page in range(start_page + 1, end_page + 1):
        url = f"{base_url}?page={page}&per_page={per_page}&direction=desc&order_by=growth"
        
        try:
            print(f"Fetching page {page}...")
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            if 'data' not in data or 'data' not in data['data']:
                print(f"Unexpected data structure on page {page}: {data}")
                continue

            tools: List[Dict[str, Any]] = data['data']['data']
            if not tools:
                print(f"No data returned for page {page}. Stopping.")
                break # Assume no more data

            with open(output_csv, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                for tool in tools:
                    # Convert tags list to a comma-separated string
                    if 'tags' in tool:
                        tool['tags'] = ', '.join(tool['tags'])
                    writer.writerow(tool)

            # Be polite and add a slightly varied delay
            time.sleep(random.uniform(0.5, 1.5))

        except requests.exceptions.RequestException as e:
            print(f"Error fetching page {page}: {e}")
            print(f"Response content (if any): {getattr(e.response, 'text', 'N/A')}")
            # Depending on the error, you might want to retry or just continue
            # For now, we'll continue to the next page
            continue

    print(f"Data fetching complete. Results saved to {output_csv}")


if __name__ == "__main__":
    API_BASE_URL = "https://www.toolify.ai/self-api/v1/top/month-top"
    START_PAGE = 1
    END_PAGE = 5400 # As specified
    PER_PAGE = 50
    OUTPUT_FILE = "all_ai_tools.csv"

    fetch_all_ai_tools(API_BASE_URL, START_PAGE, END_PAGE, PER_PAGE, OUTPUT_FILE)