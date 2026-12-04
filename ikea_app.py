import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


MODEL_PATH = Path(__file__).with_name("ikea_model.joblib")


def ask_category() -> str:
    while True:
        category = input("카테고리를 입력하세요: ").strip()
        if category:
            return category
        print("카테고리는 비워 둘 수 없습니다.")


def ask_dimension(label: str) -> float:
    while True:
        value = input(f"{label}(cm)를 입력하세요: ").strip()
        try:
            dimension = float(value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue
        if dimension > 0:
            return dimension
        print("0보다 큰 값을 입력해 주세요.")


def ask_price() -> float:
    while True:
        value = input("실제 판매 가격을 입력하세요: ").strip()
        try:
            price = float(value)
        except ValueError:
            print("숫자로 입력해 주세요.")
            continue
        if price > 0:
            return price
        print("0보다 큰 값을 입력해 주세요.")


def collect_features() -> pd.DataFrame:
    category = ask_category()
    width = ask_dimension("가로")
    depth = ask_dimension("세로(깊이)")
    height = ask_dimension("높이")

    return pd.DataFrame(
        [
            {
                "category": category,
                "depth": depth,
                "height": height,
                "width": width,
                "designer": float("nan"),
            }
        ]
    )


def predict_price(model: Pipeline) -> None:
    features = collect_features()
    log_price = float(model.predict(features)[0])
    price = max(0.0, math.expm1(log_price))
    print(f"예상 가격: {price:,.2f}")


def compare_price(model: Pipeline) -> None:
    features = collect_features()
    actual_price = ask_price()
    log_price = float(model.predict(features)[0])
    predicted_price = max(0.0, math.expm1(log_price))
    lower_bound = predicted_price * 0.85
    upper_bound = predicted_price * 1.15

    if actual_price < lower_bound and not math.isclose(
        actual_price, lower_bound, rel_tol=1e-12
    ):
        assessment = "저렴한 편"
    elif actual_price > upper_bound and not math.isclose(
        actual_price, upper_bound, rel_tol=1e-12
    ):
        assessment = "비싼 편"
    else:
        assessment = "적정"

    print(f"모델 예측 가격: {predicted_price:,.2f}")
    print(f"실제 판매 가격: {actual_price:,.2f}")
    print(f"가격 평가: {assessment}")


def show_price_per_volume(model: Pipeline) -> None:
    features = collect_features()
    width = float(features.iloc[0]["width"])
    depth = float(features.iloc[0]["depth"])
    height = float(features.iloc[0]["height"])
    volume = width * depth * height / 1_000_000

    log_price = float(model.predict(features)[0])
    predicted_price = max(0.0, math.expm1(log_price))
    price_per_volume = predicted_price / volume

    print(f"부피: {volume:,.4f} ㎥")
    print(f"모델 예측 가격: {predicted_price:,.2f}")
    print(f"㎥당 가격: {price_per_volume:,.2f}")


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"학습된 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    while True:
        print("\n===== IKEA 가격 예측 =====")
        print("1. 가격 예측")
        print("2. 실제 판매 가격 평가")
        print("3. ㎥당 가격 계산")
        print("0. 종료")
        choice = input("기능을 선택하세요: ").strip()

        if choice == "1":
            predict_price(model)
        elif choice == "2":
            compare_price(model)
        elif choice == "3":
            show_price_per_volume(model)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("0, 1, 2, 3 중에서 선택해 주세요.")


if __name__ == "__main__":
    main()
