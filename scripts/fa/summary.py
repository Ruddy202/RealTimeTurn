import argparse

from rtt.eval.evaluator import table


def main():
    parser = argparse.ArgumentParser(description="Print the FA Predictor result table for a split.")
    parser.add_argument("--split", default="test", choices=("dev", "test"))
    a = parser.parse_args()
    print(table(a.split).to_string())


if __name__ == "__main__":
    main()
