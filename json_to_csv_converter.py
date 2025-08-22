import json
import csv


def convert_json_to_csv(json_file_path: str, csv_file_path: str) -> None:
    """
    Converts the month-top.json file to a CSV file.

    Args:
        json_file_path: Path to the input JSON file.
        csv_file_path: Path to the output CSV file.
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as json_file:
            # The file contains a JSON object, not an array
            data = json.load(json_file)
            
        if 'data' not in data or 'data' not in data['data']:
            print(f"Unexpected data structure in {json_file_path}")
            return
            
        tools = data['data']['data']
        
        if not tools:
            print("No tool data found in the JSON file.")
            return
            
        # Get fieldnames from the first tool
        sample_tool = tools[0]
        fieldnames = list(sample_tool.keys())
        
        # Handle the 'tags' field which is a list
        if 'tags' in fieldnames:
            fieldnames.remove('tags')
            fieldnames.append('tags') # Ensure 'tags' is at the end
            
        with open(csv_file_path, 'w', newline='', encoding='utf-8') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            
            for tool in tools:
                # Convert tags list to a comma-separated string
                if 'tags' in tool:
                    tool['tags'] = ', '.join(tool['tags'])
                writer.writerow(tool)
                
        print(f"Successfully converted {json_file_path} to {csv_file_path}")
        
    except FileNotFoundError:
        print(f"Error: File {json_file_path} not found.")
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


if __name__ == "__main__":
    INPUT_JSON = "month-top.json"
    OUTPUT_CSV = "ai_tools_from_json.csv"
    
    convert_json_to_csv(INPUT_JSON, OUTPUT_CSV)