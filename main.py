from __future__ import annotations

from app_service import FaceRecognitionService


def main() -> None:
    service = FaceRecognitionService()
    print("FaceReg MVP")
    print(f"Database: {service.config.database_path}")
    print("Run UI with: streamlit run ui/dashboard.py")


if __name__ == "__main__":
    main()
