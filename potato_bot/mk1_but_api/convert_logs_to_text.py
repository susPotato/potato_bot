import os
import json
import glob

def convert_logs():
    # Define directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    logs_dir = os.path.join(base_dir, 'simulation_logs')
    output_dir = os.path.join(logs_dir, 'readable')

    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # Find all JSON log files
    json_files = glob.glob(os.path.join(logs_dir, '*.json'))
    
    if not json_files:
        print("No JSON log files found.")
        return

    print(f"Found {len(json_files)} log files.")

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Construct output filename
            filename = os.path.basename(json_file)
            name_without_ext = os.path.splitext(filename)[0]
            txt_filename = f"{name_without_ext}.txt"
            output_path = os.path.join(output_dir, txt_filename)

            with open(output_path, 'w', encoding='utf-8') as out:
                for entry in data:
                    speaker = entry.get('speaker', 'Unknown')
                    message = entry.get('message', '')
                    # turn = entry.get('turn', '') # Optional: include turn info if needed
                    
                    out.write(f"{speaker}:\n{message}\n\n")
            
            print(f"Converted: {filename} -> readable/{txt_filename}")

        except Exception as e:
            print(f"Failed to convert {json_file}: {e}")

if __name__ == "__main__":
    convert_logs()
