import requests
import json
import argparse
import os

parser = argparse.ArgumentParser(description="My script description")        # Positional
parser.add_argument("--file", type=str, help="relative directory path of audio file to analyze") # Optional
args = parser.parse_args()

if args.file:
    file_path = args.file
else:
    print("Error: --file argument is required. Use --help for more information.")
    exit(1)

if not os.path.isfile(file_path):
    print(f"Error: File '{file_path}' does not exist.")
    exit(1)

# 1. Set stream=True to keep the connection open
response = requests.post('http://localhost:8086/upload', files={'file': open(file_path, 'rb')}, stream=True)

# 2. Iterate over the lines as they arrive
for line in response.iter_lines():
    if line:  # Filter out keep-alive newlines
        # 3. Decode the bytes and parse each line as its own JSON object
        decoded_line = line.decode('utf-8')
        try:
            data = json.loads(decoded_line)
            if data.get("stage") == "complete":
                print("Final Result:\n", data.get("results").get("analysis"))
            else:
                print(data)  # Process your data here
        except json.JSONDecodeError as e:
            print(f"Failed to parse line: {e}")