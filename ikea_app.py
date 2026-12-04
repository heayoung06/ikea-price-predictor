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


def predict_price(model: Pipeline) -> None:
    category = ask_category()
    width = ask_dimension("가로")
    depth = ask_dimension("세로(깊이)")
    height = ask_dimension("높이")

    features = pd.DataFrame(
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
    log_price = float(model.predict(features)[0])
    price = max(0.0, math.expm1(log_price))
    print(f"예상 가격: {price:,.2f}")


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"학습된 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)

    while True:
        print("\n===== IKEA 가격 예측 =====")
        print("1. 가격 예측")
        print("2. 기능 2 (미구현)")
        print("3. 기능 3 (미구현)")
        print("0. 종료")
        choice = input("기능을 선택하세요: ").strip()

        if choice == "1":
            predict_price(model)
        elif choice in {"2", "3"}:
            print("해당 기능은 아직 구현되지 않았습니다.")
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("0, 1, 2, 3 중에서 선택해 주세요.")


if __name__ == "__main__":
    main()
