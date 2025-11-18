import psutil
import time
import pandas as pd
import joblib
import argparse
import os

def collect_process_data():
    data = []

    for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent', 'num_threads']):
        try:
            info = proc.info
            data.append(info)
        except:
            pass

    df = pd.DataFrame(data)
    df.to_csv("data/live_process_data.csv", index=False)
    print("[+] Process data collected in data/live_process_data.csv")


def load_models():
    iso_path = "models/isolation_forest.pkl"
    ell_path = "models/elliptic_envelope.pkl"

    if not os.path.exists(iso_path) or not os.path.exists(ell_path):
        print("[-] Model files missing! Train first using: python train_model.py --input <csv>")
        exit()

    iso = joblib.load(iso_path)
    ell = joblib.load(ell_path)
    print("[+] Models loaded successfully.")
    return iso, ell


def monitor(iso, ell):
    print("[+] Real-time Process Monitoring Started...")
    print("-------------------------------------------")

    while True:
        data = []

        for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_percent', 'num_threads']):
            try:
                info = proc.info
                data.append(info)
            except:
                pass

        df = pd.DataFrame(data)

        if df.empty:
            continue

        features = df[['cpu_percent', 'memory_percent', 'num_threads']].fillna(0)

        iso_pred = iso.predict(features)
        ell_pred = ell.predict(features)

        for i, row in df.iterrows():
            if iso_pred[i] == -1 or ell_pred[i] == -1:
                print(f"[ALERT] Suspicious Process Detected → {row['name']} (PID: {row['pid']})")

                with open("alerts.log", "a") as f:
                    f.write(
                        f"ALERT,{time.time()},{row['pid']},{row['name']},"
                        f"{row['cpu_percent']},{row['memory_percent']},{row['num_threads']}\n"
                    )

        time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true", help="Collect process data")
    args = parser.parse_args()

    if args.collect:
        collect_process_data()
    else:
        iso, ell = load_models()
        monitor(iso, ell)

