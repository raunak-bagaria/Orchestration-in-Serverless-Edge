import csv
from collections import defaultdict
import os

def main():
    # Use relative path if the script is in the same directory, or absolute path
    # Here we resolve relative to the script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(script_dir, 'cold_start_alerts.csv')
    
    # Alternatively, use absolute path directly if needed
    if not os.path.exists(csv_file):
        csv_file = '/home/raunak/Desktop/PESU/Capstone/Phase-2/Orchestration-in-Serverless-Edge/sim/forecast_output/cold_start_alerts.csv'

    func_risks = defaultdict(list)
    
    try:
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                func = row['func']
                risk = float(row['cold_start_risk_pct'])
                func_risks[func].append(risk)
                
        print(f"{'Function':<10} | {'Average Cold Start Risk (%)'}")
        print("-" * 40)
        
        # Calculate averages and sort by descending order of average risk
        func_avg_risks = []
        for func, risks in func_risks.items():
            avg_risk = sum(risks) / len(risks)
            func_avg_risks.append((func, avg_risk))
            
        func_avg_risks.sort(key=lambda x: x[1], reverse=True)
        
        for func, avg_risk in func_avg_risks:
            print(f"{func:<10} | {avg_risk:.4f}%")
            
    except FileNotFoundError:
        print(f"Error: Could not find '{csv_file}'")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
