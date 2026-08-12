from src.pipeline import run_pipeline


def main() -> None:
    result = run_pipeline()

    print("\nRun summary")
    print(f"Historical days: {result['historical_days']}")
    print(f"Training rows: {result['training_rows']}")
    print(f"Holdout days: {result['test_days']}")
    print(f"Future forecast days: {result['future_days']}")
    print(
        f"Model MAPE: {result['model_mape_pct']:.2f}%"
    )
    print(
        f"Baseline MAPE: "
        f"{result['baseline_mape_pct']:.2f}%"
    )
    print(
        f"MAPE improvement vs baseline: "
        f"{result['mape_improvement_pct']:.1f}%"
    )
    print(f"Model R²: {result['model_r2']:.3f}")


if __name__ == "__main__":
    main()
