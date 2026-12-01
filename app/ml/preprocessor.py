import re
import unicodedata


class TextPreprocessor:
    """
    Preprocesador y limpiador de texto v2 para comentarios de Live Commerce (Basic 21 - PROY).
    Implementa exactamente clean_comment_v2 de notebooks/seccion2.py:
    - Conversión a minúsculas
    - Anonimización de correos (tokemail) y teléfonos peruanos (toktel) — Ley N.° 29733
    - Preservación explícita de emojis como token tokemoji (Corrección O1)
    - Preservación explícita de signos de interrogación como token tokpregunta (Corrección O4)
    - Eliminación de tildes mediante normalización NFD (Corrección O4)
    - Reducción de letras consecutivas repetidas ('holaaaa' -> 'hola')
    - Limpieza de puntuación residual y espacios múltiples
    """

    PHONE_REGEX = re.compile(r'(\+?51)?\s*9\d{2}[\s.-]?\d{3}[\s.-]?\d{3}')
    EMAIL_REGEX = re.compile(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+')
    REPEATED_LETTERS_REGEX = re.compile(r'(.)\1{2,}', re.IGNORECASE)
    EMOJI_REGEX = re.compile('[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2764]\uFE0F?')

    @classmethod
    def mask_pii(cls, text: str) -> str:
        """Enmascara teléfonos y correos en el texto original antes de persistir logs (Ley N.° 29733)."""
        if not text or not isinstance(text, str):
            return ""
        masked = cls.EMAIL_REGEX.sub("<EMAIL>", text)
        masked = cls.PHONE_REGEX.sub("<TEL>", masked)
        return masked.strip()

    @classmethod
    def clean_v1(cls, text: str) -> str:
        """Preprocesamiento original de APF3 (conservado como referencia histórica)."""
        if not text or not isinstance(text, str):
            return ""
        cleaned = text.lower().strip()
        cleaned = cls.EMAIL_REGEX.sub("<EMAIL>", cleaned)
        cleaned = cls.PHONE_REGEX.sub("<TEL>", cleaned)
        cleaned = cls.REPEATED_LETTERS_REGEX.sub(r"\1", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    @classmethod
    def clean(cls, text: str) -> str:
        """Preprocesamiento v2 (clean_comment_v2) requerido por intent_pipeline_v2.joblib."""
        if not text or not isinstance(text, str):
            return ""

        cleaned = str(text).lower().strip()
        cleaned = cls.EMAIL_REGEX.sub(" tokemail ", cleaned)
        cleaned = cls.PHONE_REGEX.sub(" toktel ", cleaned)
        cleaned = cls.EMOJI_REGEX.sub(" tokemoji ", cleaned)
        cleaned = cleaned.replace("?", " tokpregunta ").replace("¿", " tokpregunta ")
        cleaned = "".join(
            ch for ch in unicodedata.normalize("NFD", cleaned)
            if unicodedata.category(ch) != "Mn"
        )
        cleaned = cls.REPEATED_LETTERS_REGEX.sub(r"\1", cleaned)
        cleaned = re.sub(r"[^\w\s]", " ", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()


preprocessor = TextPreprocessor()
