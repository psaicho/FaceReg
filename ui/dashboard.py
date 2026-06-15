from __future__ import annotations

from io import BytesIO
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app_service import FaceRecognitionService
from recognition.face_recognizer import FaceRecognitionError
from recognition.matcher import IdentificationResult

try:
    import streamlit as st
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit("Streamlit is not installed. Run: pip install -r requirements.txt") from exc


def _save_upload(uploaded_file: object) -> str:
    suffix = Path(uploaded_file.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


def _save_bytes(payload: bytes, suffix: str = ".jpg") -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(payload)
        return tmp.name


def _clipboard_image_bytes() -> bytes | None:
    try:
        from PIL import Image, ImageGrab
    except ModuleNotFoundError as exc:
        raise RuntimeError("Brakuje biblioteki Pillow do odczytu schowka.") from exc

    clipboard = ImageGrab.grabclipboard()
    image = None
    if isinstance(clipboard, Image.Image):
        image = clipboard
    elif isinstance(clipboard, list) and clipboard:
        image = Image.open(clipboard[0])

    if image is None:
        return None

    if image.mode not in {"RGB", "L"}:
        image = image.convert("RGB")
    output = BytesIO()
    image.save(output, format="JPEG", quality=95)
    return output.getvalue()


def _payload_from_source(source: str, uploaded_file: object | None) -> tuple[bytes | None, str]:
    if source == "Schowek":
        return _clipboard_image_bytes(), ".jpg"
    if uploaded_file is None:
        return None, ".jpg"
    return bytes(uploaded_file.getbuffer()), Path(uploaded_file.name).suffix or ".jpg"


def _show_result(result) -> None:
    nearest = f" Najbliżej: {result.display_name}." if result.display_name else ""
    if result.result == IdentificationResult.RECOGNIZED:
        st.success(f"Rozpoznano: {result.display_name} ({result.similarity_score:.2%})")
    elif result.result == IdentificationResult.LOW_CONFIDENCE:
        st.warning(f"Niska pewność. Wykonaj ponowne zdjęcie. Wynik: {result.similarity_score:.2%}.{nearest}")
    elif result.result == IdentificationResult.UNCERTAIN:
        st.warning(f"Wynik niepewny, wymagana weryfikacja operatora. Wynik: {result.similarity_score:.2%}.{nearest}")
    elif result.result == IdentificationResult.NO_FACE:
        st.error("Nie wykryto twarzy. Spróbuj ponownie.")
    elif result.result == IdentificationResult.ERROR_CAMERA:
        st.error("Błąd kamery. Sprawdź źródło obrazu.")
    else:
        st.error(f"Osoba nierozpoznana. Wynik: {result.similarity_score:.2%}.{nearest}")


def _flash_success(message: str) -> None:
    st.session_state["admin_success_message"] = message


def _next_admin_form_version() -> None:
    st.session_state["admin_form_version"] = st.session_state.get("admin_form_version", 0) + 1


def _clear_pending_new_user() -> None:
    st.session_state.pop("pending_new_user", None)


def _clear_identification_template_candidate() -> None:
    st.session_state.pop("identification_template_candidate", None)


def main() -> None:
    st.set_page_config(page_title="FaceReg MVP", layout="wide")
    service = FaceRecognitionService()

    st.title("FaceReg MVP")
    identify_tab, admin_tab, audit_tab = st.tabs(["Identyfikacja", "Administracja", "Audit log"])
    users = service.repository.list_users()

    with identify_tab:
        if "identify_success_message" in st.session_state:
            st.success(st.session_state.pop("identify_success_message"))

        uploaded = st.file_uploader("Zdjęcie do identyfikacji", type=["jpg", "jpeg", "png"])
        col_upload, col_clipboard, col_camera = st.columns(3)
        with col_upload:
            if st.button("Identyfikuj ze zdjęcia", disabled=uploaded is None):
                _clear_identification_template_candidate()
                payload = bytes(uploaded.getbuffer())
                suffix = Path(uploaded.name).suffix or ".jpg"
                image_path = _save_bytes(payload, suffix)
                st.image(payload, caption="Obraz przekazany do identyfikacji", width=320)
                result = service.identify_image(image_path)
                _show_result(result)
                target_user_id = result.user_id or result.nearest_user_id
                if target_user_id and result.similarity_score > service.DUPLICATE_CHECK_THRESHOLD:
                    st.session_state["identification_template_candidate"] = {
                        "photo": payload,
                        "suffix": suffix,
                        "user_id": target_user_id,
                        "name": result.display_name,
                        "score": result.similarity_score,
                    }
        with col_clipboard:
            if st.button("Identyfikuj ze schowka"):
                _clear_identification_template_candidate()
                try:
                    payload = _clipboard_image_bytes()
                except Exception as exc:
                    st.error(f"Nie udało się pobrać obrazu ze schowka: {exc}")
                    payload = None
                if payload is None:
                    st.error("W schowku nie znaleziono obrazu.")
                else:
                    image_path = _save_bytes(payload, ".jpg")
                    st.image(payload, caption="Obraz ze schowka przekazany do identyfikacji", width=320)
                    result = service.identify_image(image_path)
                    _show_result(result)
                    target_user_id = result.user_id or result.nearest_user_id
                    if target_user_id and result.similarity_score > service.DUPLICATE_CHECK_THRESHOLD:
                        st.session_state["identification_template_candidate"] = {
                            "photo": payload,
                            "suffix": ".jpg",
                            "user_id": target_user_id,
                            "name": result.display_name,
                            "score": result.similarity_score,
                        }
        with col_camera:
            if st.button("Identyfikuj z kamery"):
                _clear_identification_template_candidate()
                result, frame_payload = service.identify_camera_frame_with_preview()
                if frame_payload:
                    st.image(frame_payload, caption="Klatka przechwycona z kamery", width=320)
                _show_result(result)
                target_user_id = result.user_id or result.nearest_user_id
                if frame_payload and target_user_id and result.similarity_score > service.DUPLICATE_CHECK_THRESHOLD:
                    st.session_state["identification_template_candidate"] = {
                        "photo": frame_payload,
                        "suffix": ".jpg",
                        "user_id": target_user_id,
                        "name": result.display_name,
                        "score": result.similarity_score,
                    }

        template_candidate = st.session_state.get("identification_template_candidate")
        if template_candidate:
            st.info(
                "Możesz dopisać to zdjęcie do wzorców. Najbliżej rozpoznano: "
                f"{template_candidate['name']} ({template_candidate['score']:.2%})."
            )
            if not users:
                st.warning("Brak użytkowników w bazie.")
                if st.button("Zamknij"):
                    _clear_identification_template_candidate()
                    st.rerun()
            else:
                default_user_index = 0
                for index, user in enumerate(users):
                    if user.id == template_candidate["user_id"]:
                        default_user_index = index
                        break
                selected_template_user = st.selectbox(
                    "Docelowa osoba dla tego zdjęcia",
                    users,
                    index=default_user_index,
                    format_func=lambda user: f"{user.id}: {user.first_name} {user.last_name}",
                    key="identified_template_target_user",
                )
                candidate_cols = st.columns(2)
                if candidate_cols[0].button("Dodaj do wzorca wybranej osoby", type="primary"):
                    image_path = _save_bytes(template_candidate["photo"], template_candidate["suffix"])
                    try:
                        with st.spinner("Dodaję zdjęcie do wzorca..."):
                            added = service.add_templates_to_user_from_image(selected_template_user.id, image_path)
                    except Exception as exc:
                        st.error(f"Nie udało się dodać zdjęcia do wzorca: {exc}")
                    else:
                        _clear_identification_template_candidate()
                        st.session_state["identify_success_message"] = (
                            f"Dodano {added} wzorzec/wzorce dla: {selected_template_user.first_name} {selected_template_user.last_name}"
                        )
                        st.rerun()
                if candidate_cols[1].button("Nie dodawaj"):
                    _clear_identification_template_candidate()
                    st.rerun()
    with admin_tab:
        if "admin_success_message" in st.session_state:
            st.success(st.session_state.pop("admin_success_message"))

        template_counts = service.repository.template_counts_by_user()
        admin_form_version = st.session_state.get("admin_form_version", 0)

        st.subheader("Dodaj użytkownika")
        st.caption("Tryb MVP ma poluzowane progi rozpoznawania i zapisuje warianty wzorca dla zdjęcia.")
        details_col, photo_col = st.columns([2, 1], vertical_alignment="top")
        with details_col:
            first_name = st.text_input("Imię", key=f"first_name_{admin_form_version}")
            last_name = st.text_input("Nazwisko", key=f"last_name_{admin_form_version}")
        with photo_col:
            photo_source = st.radio(
                "Źródło zdjęcia wzorcowego",
                ["Plik", "Aparat", "Schowek"],
                horizontal=True,
                key=f"photo_source_{admin_form_version}",
            )
            if photo_source == "Aparat":
                photo = st.camera_input("Zrób zdjęcie wzorcowe", key=f"admin_camera_photo_{admin_form_version}", width=280)
            elif photo_source == "Schowek":
                st.info("Skopiuj obraz do schowka i kliknij `Dodaj`.")
                photo = None
            else:
                photo = st.file_uploader(
                    "Zdjęcie wzorcowe",
                    type=["jpg", "jpeg", "png"],
                    key=f"admin_photo_{admin_form_version}",
                    width=280,
                )
        if st.button("Dodaj", type="primary", key=f"add_user_button_{admin_form_version}"):
            if not first_name or not last_name:
                st.error("Imię i nazwisko są wymagane.")
            else:
                try:
                    photo_payload, photo_suffix = _payload_from_source(photo_source, photo)
                except Exception as exc:
                    st.error(f"Nie udało się pobrać obrazu: {exc}")
                    photo_payload = None
                    photo_suffix = ".jpg"
                if photo_payload is None:
                    st.error("Zdjęcie jest wymagane.")
                else:
                    image_path = _save_bytes(photo_payload, photo_suffix)
                    try:
                        with st.spinner("Sprawdzam, czy osoba już istnieje w bazie..."):
                            nearest = service.nearest_existing_user_for_image(image_path)
                    except FaceRecognitionError as exc:
                        st.error(f"Nie udało się przetworzyć zdjęcia: {exc}")
                    except Exception as exc:
                        st.error(f"Nie udało się sprawdzić bazy: {exc}")
                    else:
                        if nearest.user_id is not None and nearest.similarity_score > service.DUPLICATE_CHECK_THRESHOLD:
                            st.session_state["pending_new_user"] = {
                                "first_name": first_name,
                                "last_name": last_name,
                                "photo": photo_payload,
                                "suffix": photo_suffix,
                                "nearest_user_id": nearest.user_id,
                                "nearest_name": nearest.display_name,
                                "nearest_score": nearest.similarity_score,
                            }
                            st.rerun()
                        else:
                            try:
                                with st.spinner("Przetwarzam zdjęcie i zapisuję użytkownika..."):
                                    user_id = service.register_user_from_image(first_name, last_name, image_path)
                            except FaceRecognitionError as exc:
                                st.error(f"Nie udało się przetworzyć zdjęcia: {exc}")
                            except Exception as exc:
                                st.error(f"Nie udało się zapisać użytkownika: {exc}")
                            else:
                                _flash_success(f"Użytkownik zapisany, ID: {user_id}")
                                _next_admin_form_version()
                                st.rerun()

        pending_user = st.session_state.get("pending_new_user")
        if pending_user:
            st.warning(
                "Ta twarz jest podobna do osoby w bazie. "
                f"Najbliżej: {pending_user['nearest_name']} ({pending_user['nearest_score']:.2%})."
            )
            decision_cols = st.columns(3)
            if decision_cols[0].button("Utwórz nowego użytkownika", type="primary"):
                image_path = _save_bytes(pending_user["photo"], pending_user["suffix"])
                try:
                    with st.spinner("Zapisuję nowego użytkownika..."):
                        user_id = service.register_user_from_image(
                            pending_user["first_name"],
                            pending_user["last_name"],
                            image_path,
                        )
                except Exception as exc:
                    st.error(f"Nie udało się zapisać użytkownika: {exc}")
                else:
                    _clear_pending_new_user()
                    _flash_success(f"Użytkownik zapisany, ID: {user_id}")
                    _next_admin_form_version()
                    st.rerun()
            if decision_cols[1].button("Dodaj zdjęcie do tej osoby"):
                image_path = _save_bytes(pending_user["photo"], pending_user["suffix"])
                try:
                    with st.spinner("Dodaję zdjęcie do istniejącej osoby..."):
                        added = service.add_templates_to_user_from_image(pending_user["nearest_user_id"], image_path)
                except Exception as exc:
                    st.error(f"Nie udało się dodać zdjęcia do istniejącej osoby: {exc}")
                else:
                    _clear_pending_new_user()
                    _flash_success(f"Dodano {added} wzorzec/wzorce dla: {pending_user['nearest_name']}")
                    _next_admin_form_version()
                    st.rerun()
            if decision_cols[2].button("Anuluj"):
                _clear_pending_new_user()
                st.rerun()

        st.subheader("Dodaj zdjęcie do istniejącej osoby")
        if not users:
            st.info("Najpierw dodaj użytkownika.")
        else:
            details_col, photo_col = st.columns([2, 1], vertical_alignment="top")
            with details_col:
                selected_user = st.selectbox(
                    "Osoba",
                    users,
                    format_func=lambda user: f"{user.id}: {user.first_name} {user.last_name}",
                    key="extra_template_user",
                )
            with photo_col:
                template_photo_source = st.radio(
                    "Źródło dodatkowego zdjęcia",
                    ["Plik", "Aparat", "Schowek"],
                    horizontal=True,
                    key="extra_photo_source",
                )
                if template_photo_source == "Aparat":
                    template_photo = st.camera_input("Zrób dodatkowe zdjęcie", key="extra_camera_photo", width=280)
                elif template_photo_source == "Schowek":
                    st.info("Skopiuj obraz do schowka i kliknij `Dodaj zdjęcie do osoby`.")
                    template_photo = None
                else:
                    template_photo = st.file_uploader(
                        "Dodatkowe zdjęcie wzorcowe",
                        type=["jpg", "jpeg", "png"],
                        key="extra_template_photo",
                        width=280,
                    )
            if st.button("Dodaj zdjęcie do osoby", type="primary"):
                try:
                    template_payload, template_suffix = _payload_from_source(template_photo_source, template_photo)
                except Exception as exc:
                    st.error(f"Nie udało się pobrać obrazu: {exc}")
                    template_payload = None
                    template_suffix = ".jpg"
                if template_payload is None:
                    st.error("Zdjęcie jest wymagane.")
                else:
                    image_path = _save_bytes(template_payload, template_suffix)
                    try:
                        with st.spinner("Przetwarzam dodatkowe zdjęcie..."):
                            added = service.add_templates_to_user_from_image(selected_user.id, image_path)
                    except FaceRecognitionError as exc:
                        st.error(f"Nie udało się przetworzyć zdjęcia: {exc}")
                    except Exception as exc:
                        st.error(f"Nie udało się dodać zdjęcia: {exc}")
                    else:
                        _flash_success(
                            f"Dodano {added} wzorzec/wzorce dla: {selected_user.first_name} {selected_user.last_name}"
                        )
                        st.rerun()

        st.subheader("Użytkownicy")
        for user in users:
            cols = st.columns([1, 4, 2, 2])
            cols[0].write(user.id)
            cols[1].write(f"{user.first_name} {user.last_name}")
            cols[2].write(f"Wzorce: {template_counts.get(user.id, 0)}")
            if cols[3].button("Usuń", key=f"delete_{user.id}"):
                service.repository.delete_user(user.id)
                st.rerun()

    with audit_tab:
        rows = service.repository.history(limit=200)
        st.dataframe([dict(row) for row in rows], width="stretch")


if __name__ == "__main__":
    main()
