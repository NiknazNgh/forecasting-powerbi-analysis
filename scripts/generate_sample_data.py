from src.config import INPUT_FILE
from src.data_generation import generate_synthetic_demand


def main() -> None:
    INPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_demand()
    df.to_csv(INPUT_FILE, index=False)

    print(f"Created: {INPUT_FILE}")
    print(f"Rows: {len(df)}")
    print(
        f"Date range: {df['date'].min().date()} "
        f"to {df['date'].max().date()}"
    )


if __name__ == "__main__":
    main()
