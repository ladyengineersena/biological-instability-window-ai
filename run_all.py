"""
Run full pipeline: generate synthetic data -> train model.
Execute from project root: python run_all.py
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

def main():
    print("1. Generating synthetic instability data...")
    from data.synthetic_instability_generator import generate
    generate()
    print("   Done. data/synthetic_instability.csv written.\n")

    print("2. Training model...")
    import subprocess
    subprocess.run([sys.executable, "training/train_model.py"], check=True)
    print("\n3. Pipeline complete. Run analysis with:")
    print("   python analysis/instability_profile_analysis.py")

if __name__ == "__main__":
    main()
