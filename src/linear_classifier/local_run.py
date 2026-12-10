import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", choices=["lp", "centroid"], default="centroid")
    parser.add_argument("-n", "--mode", choices=["local"], default="local")
    args = parser.parse_args()

    from .classifier import main as run_local
    run_local(model=args.model)

if __name__ == "__main__":
    main()