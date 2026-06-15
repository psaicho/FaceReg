from __future__ import annotations

import textwrap
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, JpegImagePlugin  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "report_assets"
SCREEN_DIR = OUT_DIR / "screenshots"
PDF_PATH = ROOT / "sprawozdanie_facereg_mvp.pdf"

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

W, H = 1240, 1754
M = 86
BG = (248, 250, 252)
INK = (15, 23, 42)
MUTED = (71, 85, 105)
LINE = (203, 213, 225)
ACCENT = (185, 28, 28)
PANEL = (255, 255, 255)


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_MONO if mono else FONT_BOLD if bold else FONT, size)


def page() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    return img, ImageDraw.Draw(img)


def draw_wrapped(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], size: int = 32, width: int = 62,
                 fill: tuple[int, int, int] = INK, bold: bool = False, leading: int = 10) -> int:
    x, y = xy
    f = font(size, bold=bold)
    for paragraph in text.split("\n"):
        lines = textwrap.wrap(paragraph, width=width) or [""]
        for line in lines:
            draw.text((x, y), line, font=f, fill=fill)
            y += size + leading
        y += leading
    return y


def header(draw: ImageDraw.ImageDraw, title: str, subtitle: str | None = None) -> int:
    draw.text((M, 64), "FaceReg MVP", font=font(30, bold=True), fill=ACCENT)
    draw.line((M, 112, W - M, 112), fill=LINE, width=2)
    y = 150
    draw.text((M, y), title, font=font(50, bold=True), fill=INK)
    y += 72
    if subtitle:
        y = draw_wrapped(draw, subtitle, (M, y), size=26, width=78, fill=MUTED)
    return y + 20


def bullet_list(draw: ImageDraw.ImageDraw, items: list[str], x: int, y: int, size: int = 27, width: int = 66) -> int:
    f = font(size)
    for item in items:
        draw.ellipse((x, y + 11, x + 10, y + 21), fill=ACCENT)
        lines = textwrap.wrap(item, width=width)
        for i, line in enumerate(lines):
            draw.text((x + 28, y), line, font=f, fill=INK if i == 0 else MUTED)
            y += size + 9
        y += 12
    return y


def card(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], title: str, body: list[str]) -> None:
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=18, fill=PANEL, outline=LINE, width=2)
    draw.text((x1 + 28, y1 + 24), title, font=font(30, bold=True), fill=INK)
    bullet_list(draw, body, x1 + 30, y1 + 78, size=23, width=39)


def add_footer(draw: ImageDraw.ImageDraw, number: int) -> None:
    draw.line((M, H - 78, W - M, H - 78), fill=LINE, width=1)
    draw.text((M, H - 58), f"Sprawozdanie wygenerowane: {date.today().isoformat()}", font=font(18), fill=MUTED)
    draw.text((W - M - 30, H - 58), str(number), font=font(18, bold=True), fill=MUTED)


def make_cover() -> Image.Image:
    img, draw = page()
    draw.rectangle((0, 0, W, 290), fill=(15, 23, 42))
    draw.text((M, 84), "Sprawozdanie z projektu", font=font(42, bold=True), fill=(255, 255, 255))
    draw.text((M, 150), "FaceReg MVP", font=font(74, bold=True), fill=(255, 255, 255))
    draw.text((M, 245), "System rozpoznawania twarzy z panelem Streamlit i bazą SQLite",
              font=font(27), fill=(226, 232, 240))
    y = 390
    y = draw_wrapped(
        draw,
        "Dokument podsumowuje zakres wykonanej aplikacji, jej najważniejsze moduły, "
        "przepływy użytkownika, strukturę danych oraz wynik podstawowej weryfikacji testami.",
        (M, y),
        size=31,
        width=67,
        fill=INK,
    )
    card(draw, (M, y + 20, W - M, y + 330), "Najważniejsze elementy",
         [
             "rejestracja użytkowników na podstawie zdjęcia wzorcowego",
             "identyfikacja ze zdjęcia, schowka albo klatki kamery",
             "embeddingi twarzy przechowywane w SQLite",
             "audit log dla prób identyfikacji",
             "testy jednostkowe dla matchera, repozytorium i serwisu",
         ])
    add_footer(draw, 1)
    return img


def make_scope() -> Image.Image:
    img, draw = page()
    y = header(draw, "Zakres wykonania", "Co zawiera aktualna wersja MVP.")
    y = bullet_list(draw, [
        "Warstwa aplikacyjna w `app_service.py` łączy rozpoznawanie twarzy, repozytorium i kamerę.",
        "Panel `ui/dashboard.py` udostępnia zakładki: Identyfikacja, Administracja oraz Audit log.",
        "Rejestracja zapisuje użytkownika oraz jeden lub więcej wzorców twarzy.",
        "Identyfikacja porównuje embedding z aktywnymi wzorcami i klasyfikuje wynik progami A-D.",
        "Dla każdej próby zapisywany jest wpis historii z wynikiem, progiem, score, kamerą i IP.",
        "Usunięcie użytkownika usuwa powiązane wzorce przez relację `ON DELETE CASCADE`.",
    ], M, y)
    card(draw, (M, y + 30, W - M, y + 355), "Progi decyzyjne MVP",
         [
             "RECOGNIZED: score >= 0.45, tier A",
             "LOW_CONFIDENCE: score >= 0.30, tier B",
             "UNCERTAIN: score >= 0.18, tier C",
             "REJECTED: score < 0.18, tier D",
         ])
    add_footer(draw, 2)
    return img


def make_architecture() -> Image.Image:
    img, draw = page()
    y = header(draw, "Architektura", "Podział odpowiedzialności w projekcie.")
    cards = [
        ((M, y, M + 500, y + 275), "UI", ["Streamlit dashboard", "upload, aparat, schowek", "lista użytkowników i audit"]),
        ((W - M - 500, y, W - M, y + 275), "Serwis", ["rejestracja użytkownika", "identyfikacja obrazu/kamery", "obsługa błędów"]),
        ((M, y + 330, M + 500, y + 605), "Rozpoznawanie", ["DeepFace ArcFace", "fallback deterministyczny", "cosine similarity"]),
        ((W - M - 500, y + 330, W - M, y + 605), "Dane", ["SQLite", "users", "face_templates", "identification_history"]),
    ]
    for xy, title, body in cards:
        card(draw, xy, title, body)
    draw.text((M, y + 690), "Główne pliki", font=font(32, bold=True), fill=INK)
    bullet_list(draw, [
        "`app_service.py` - logika przypadków użycia",
        "`recognition/matcher.py` - podobieństwo cosinusowe i klasyfikacja wyników",
        "`recognition/face_recognizer.py` - adapter DeepFace/ArcFace",
        "`database/repository.py` - operacje SQLite i serializacja embeddingów",
        "`ui/dashboard.py` - interfejs operatora",
    ], M, y + 745, size=25)
    add_footer(draw, 3)
    return img


def make_database() -> Image.Image:
    img, draw = page()
    y = header(draw, "Baza danych", "Struktura SQLite i aktualny stan pliku `data/facereg.sqlite3`.")
    card(draw, (M, y, W - M, y + 265), "Tabele",
         [
             "`users` - dane osoby i flaga aktywności",
             "`face_templates` - embedding BLOB, model, jakość, relacja do użytkownika",
             "`identification_history` - wynik identyfikacji i metadane próby",
         ])
    card(draw, (M, y + 315, W - M, y + 555), "Aktualne liczniki z bazy",
         [
             "users: 9",
             "face_templates: 39",
             "identification_history: 121",
             "plik bazy: około 192 KB",
         ])
    draw.text((M, y + 625), "Relacje", font=font(32, bold=True), fill=INK)
    bullet_list(draw, [
        "`face_templates.user_id` wskazuje na `users.id` i usuwa wzorce kaskadowo.",
        "`identification_history.user_id` przy usunięciu użytkownika przechodzi na NULL, więc historia zostaje zachowana.",
    ], M, y + 680, size=25)
    add_footer(draw, 4)
    return img


def make_dashboard_screen() -> Image.Image:
    img, draw = page()
    y = header(draw, "Screen: dashboard", "Rzeczywisty zrzut działającej aplikacji Streamlit.")
    screenshot_path = SCREEN_DIR / "dashboard_identification.png"
    shot = Image.open(screenshot_path).convert("RGB")
    max_w = W - 2 * M
    scale = max_w / shot.width
    shot = shot.resize((max_w, int(shot.height * scale)))
    draw.rounded_rectangle((M - 12, y - 12, W - M + 12, y + shot.height + 12), radius=16, fill=(226, 232, 240))
    img.paste(shot, (M, y))
    add_footer(draw, 5)
    return img


def make_verification() -> Image.Image:
    img, draw = page()
    y = header(draw, "Weryfikacja", "Co zostało sprawdzone po złożeniu projektu.")
    card(draw, (M, y, W - M, y + 300), "Testy automatyczne",
         [
             "komenda: `env PYTHONPATH=. .venv311/bin/pytest -q`",
             "wynik: 8 passed, 1 subtests passed in 0.10s",
             "pierwsze uruchomienie bez PYTHONPATH wykazało brak ścieżki importu",
         ])
    card(draw, (M, y + 350, W - M, y + 690), "Sprawdzone obszary",
         [
             "klasyfikacja progów i similarity w matcherze",
             "operacje repozytorium SQLite",
             "przepływy serwisu aplikacyjnego",
             "start panelu Streamlit na lokalnym porcie 8502",
         ])
    add_footer(draw, 6)
    return img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pages = [
        make_cover(),
        make_scope(),
        make_architecture(),
        make_database(),
        make_dashboard_screen(),
        make_verification(),
    ]
    pages[0].save(PDF_PATH, save_all=True, append_images=pages[1:], resolution=150)
    print(PDF_PATH)


if __name__ == "__main__":
    main()
