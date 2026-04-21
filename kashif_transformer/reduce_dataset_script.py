import pandas as pd
import os

INPUT_FOLDER = "R5"
OUTPUT_FOLDER = "R5_7days"

SECONDS_IN_7_DAYS = 7 * 86400

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("🔍 Finding global start time...")

global_min_time = float("inf")
files = sorted(os.listdir(INPUT_FOLDER))

for file in files:
    path = os.path.join(INPUT_FOLDER, file)

    try:
        # 🔥 ALWAYS use read_csv (your files are CSV)
        if not file.lower().endswith(".csv"):
            continue

        df = pd.read_csv(path)

        # Clean column names
        df.columns = df.columns.str.strip()

        if "time_worker" not in df.columns:
            print(f"⚠️ Skipping {file} (no time_worker)")
            continue

        file_min = df["time_worker"].min()

        if pd.notna(file_min):
            global_min_time = min(global_min_time, file_min)

    except Exception as e:
        print(f"❌ Error reading {file}: {e}")

print(f"✅ Global start time: {global_min_time}")

if global_min_time == float("inf"):
    print("❌ No valid data found. Exiting.")
    exit()

start_time = global_min_time
end_time = start_time + SECONDS_IN_7_DAYS

print(f"📆 Extracting {start_time} → {end_time}")

# Step 2: Filter and save
file_count = 0
row_count = 0

for file in files:
    path = os.path.join(INPUT_FOLDER, file)

    try:
        if not file.lower().endswith(".csv"):
            continue

        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()

        if "time_worker" not in df.columns:
            continue

        df_filtered = df[
            (df["time_worker"] >= start_time) &
            (df["time_worker"] < end_time)
        ]

        if not df_filtered.empty:
            out_path = os.path.join(OUTPUT_FOLDER, file)

            # Save as CSV (FASTER than Excel)
            df_filtered.to_csv(out_path, index=False)

            file_count += 1
            row_count += len(df_filtered)

    except Exception as e:
        print(f"❌ Error processing {file}: {e}")

print("✅ Done!")
print(f"📁 Files created: {file_count}")
print(f"📊 Total rows: {row_count}")