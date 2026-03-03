import pandas as pd
import os

print("--- DEBUG START ---")
try:
    # Mimic app.py logic
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, '..', 'cardio_train.csv')
    abs_path = os.path.abspath(csv_path)
    
    print(f"Base Dir: {base_dir}")
    print(f"Target CSV Path: {abs_path}")
    
    if os.path.exists(abs_path):
        print("File Exists: YES")
        try:
            df = pd.read_csv(abs_path, sep=';')
            print(f"DataFrame Loaded. Shape: {df.shape}")
            print("Columns:", df.columns.tolist())
            print("Head:\n", df.head(2))
        except Exception as csv_e:
             print(f"Error reading CSV with pandas: {csv_e}")
    else:
        print("File Exists: NO")

except Exception as e:
    print(f"General Error: {e}")
print("--- DEBUG END ---")
