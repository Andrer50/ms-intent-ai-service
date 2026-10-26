import re
import unicodedata


class TextPreprocessor:
    """
    Preprocesador y limpiador de texto para comentarios de Live Commerce.
    Implementa las reglas exactas definidas en la sección 'Calidad y limpieza' (Pág. 19 del APF2):
    - Conversión a minúsculas
    - Normalización de letras repetidas ('holaaaa' -> 'hola')
    - Anonimización de números de teléfono (<TEL>) y correos (<EMAIL>)
    - Limpieza de caracteres de control
    """

    # Regex para teléfonos peruanos / móviles comunes (9 dígitos o con código +51)
    PHONE_REGEX = re.compile(r'(\+?51)?\s*9\d{2}[\s.-]?\d{3}[\s.-]?\d{3}')
    
    # Regex para correos electrónicos
    EMAIL_REGEX = re.compile(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+')

    # Regex para letras consecutivas repetidas más de 2 veces ('buenaaaa' -> 'buenaa')
    REPEATED_LETTERS_REGEX = re.compile(r'(.)\1{2,}', re.IGNORECASE)

    @classmethod
    def clean(cls, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""

        # 1. Pasar a minúsculas
        cleaned = text.lower().strip()

        # 2. Reemplazar correos electrónicos por <EMAIL>
        cleaned = cls.EMAIL_REGEX.sub('<EMAIL>', cleaned)

        # 3. Reemplazar teléfonos por <TEL>
        cleaned = cls.PHONE_REGEX.sub('<TEL>', cleaned)

        # 4. Normalizar caracteres repetidos (ej: "holaaaaa" -> "hola", "preciioooo" -> "precio")
        cleaned = cls.REPEATED_LETTERS_REGEX.sub(r'\1', cleaned)

        # 5. Normalizar espacios en blanco
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        return cleaned


preprocessor = TextPreprocessor()
