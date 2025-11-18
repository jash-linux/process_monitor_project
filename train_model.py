#!/usr/bin/env python3
import argparse
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from joblib import dump
import os

def train(input_csv, iso_out, ell_out, contamination=0.05):
    df = pd.read_csv(input_csv)
    # Expecting columns: cpu_percent, memory_percent, num_threads
    features = df[['cpu_percent', 'memory_percent', 'num_threads']].fillna(0)

    # Isolation Forest
    iso = IsolationForest(contamination=contamination, random_state=42)
    iso.fit(features)
    dump(iso, iso_out)
    print(f"Saved IsolationForest -> {iso_out}")

    # Elliptic Envelope (robust covariance)
    ell = EllipticEnvelope(contamination=contamination)
    ell.fit(features)
    dump(ell, ell_out)
    print(f"Saved EllipticEnvelope -> {ell_out}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train anomaly detection models for process monitoring.')
    parser.add_argument('--input', '-i', required=True, help='Input CSV file with process features.')
    parser.add_argument('--iso', default='models/iso_forest.pkl', help='Output path for IsolationForest model.')
    parser.add_argument('--ell', default='models/elliptic.pkl', help='Output path for EllipticEnvelope model.')
    parser.add_argument('--contamination', type=float, default=0.05, help='Contamination parameter for the models.')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.iso) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(args.ell) or '.', exist_ok=True)
    train(args.input, args.iso, args.ell, contamination=args.contamination)
