# FaceReg MVP

Minimalna aplikacja zgodna z dokumentem `FaceRecognition_v5_FINAL.docx`: Python, SQLite, progi decyzyjne, audit log i panel Streamlit.

## Uruchomienie

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python main.py
streamlit run ui/dashboard.py
```

## Zakres MVP

- rejestracja użytkownika ze zdjęcia wzorcowego,
- zapis embeddingu w SQLite,
- identyfikacja zdjęcia lub klatki z kamery,
- progi MVP: `RECOGNIZED >= 0.45`, `LOW_CONFIDENCE >= 0.30`, `UNCERTAIN >= 0.18`, `REJECTED < 0.18`,
- audit log zapisywany dla każdej próby,
- usunięcie użytkownika z kaskadowym usunięciem wzorców.

Bez zainstalowanego DeepFace aplikacja core nadal działa testowo dla plików graficznych dzięki deterministycznemu fallbackowi embeddingu. Kamera i właściwy ArcFace wymagają instalacji zależności z `requirements.txt`.
