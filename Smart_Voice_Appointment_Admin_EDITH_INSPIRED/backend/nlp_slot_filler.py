"""Local NLP intent/entity extractor for OPD appointment slot filling.

This is a lightweight deterministic NLP pipeline (rules + patterns), not a trained
neural network. It extracts explicit, high-confidence entities from free-form
patient speech. backend/main.py performs a second validation pass before saving.
No model/API credentials are needed for slot extraction.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import re
import unicodedata

try:
    from .multilingual_answers import normalize_multilingual_utterance, normalize_answer_for_step
except ImportError:  # pragma: no cover - direct module import
    from multilingual_answers import normalize_multilingual_utterance, normalize_answer_for_step


@dataclass
class NLPResult:
    intent: str
    slots: dict[str, str] = field(default_factory=dict)
    confidence: float = 0.0
    entities_found: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    slot_confidence: dict[str, float] = field(default_factory=dict)


_SPACE = re.compile(r"\s+")
_QUESTION_CUES = re.compile(
    r"\b(?:what|when|where|why|who|which|how|can you|could you|would you|do you know|"
    r"i want to know|i need to know|is there|are there|does the|is the|will the|"
    r"how much|how long|what time|what date|can i|could i|may i|is it|are we)\b", re.I
)
_MONTH_WORD = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_TOKEN = (
    r"(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"day before yesterday|day after tomorrow|tomorrow|today|yesterday|"
    r"next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"this\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?(?:\s+(?:of\s+)?{_MONTH_WORD})?|"
    rf"{_MONTH_WORD}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?)"
)
_TIME_TOKEN = (
    r"(?:\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s+(?:o'clock|thirty|fifteen|forty-five|forty five|quarter past|quarter to)\b)?"
    r"\s*(?:a\.?m\.?|p\.?m\.?|in the morning|in the afternoon|in the evening)?|"
    r"noon|midnight|\d{1,2}:\d{2})"
)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).replace("’", "'").replace("‘", "'")
    return _SPACE.sub(" ", text).strip()


def _trim_clause(value: str, *, max_len: int = 160) -> str:
    value = normalize_text(value)
    # Cut off another labelled field or a new independent clause, while retaining
    # legitimate multi-word patient names and symptoms.
    boundaries = re.compile(
        r"\s+(?:,\s*)?(?:and\s+)?(?=(?:my\s+(?:full\s+)?name\b|my\s+(?:mobile|phone|contact)\b|"
        r"my\s+appointment\b|appointment\s+(?:date|time)\b|the appointment\b|"
        r"my symptoms\b|i have\b|i had\b|i am\b|i'm\b|book\s+(?:me|an? appointment)\b|"
        r"i want to book\b|i would like to book\b|i'd like to book\b|could you\b|can you\b|"
        r"what\b|where\b|when\b|why\b|how\b))",
        re.I,
    )
    value = boundaries.split(value, maxsplit=1)[0]
    value = value.strip(" \t,;:.!?\"'")
    return value[:max_len].strip()


def _extract_problem(text: str) -> str | None:
    patterns = [
        (r"\b(?:my health concern is|my health problem is|my problem is|the problem is|my symptoms are|i came because of)\s+(.+)", False),
        (r"\b(i have got|i've got|i have|i had|i get|i keep getting|i am having|i'm having|i have been having|"
         r"i've been having|i am experiencing|i'm experiencing|i've been experiencing|i feel|i am feeling|i'm feeling|"
         r"i suffer from|i'm suffering from|i've been suffering from|i am suffering from|i'm suffering from|i am down with|i'm down with)\s+(.+)", True),
        (r"\b(?:there is|there's)\s+(.+?\b(?:pain|fever|cough|swelling|rash|bleeding|vomiting|dizziness)\b.*)", False),
    ]
    for pattern, prefix_mode in patterns:
        match = re.search(pattern, text, re.I)
        if not match:
            continue
        raw_candidate = match.group(2) if prefix_mode else match.group(1)
        candidate = _trim_clause(raw_candidate, max_len=240)
        # If the patient adds a side question after the symptom, keep the symptom
        # clause only; process_turn separately routes the question to Puter.
        candidate = re.split(
            r"(?:,|;|\band\b)\s*(?=(?:should i|can i|could i|what|why|when|where|how|is it|will it|would it|do i|does it|could you|can you)\b)",
            candidate, maxsplit=1, flags=re.I,
        )[0].strip(" ,;.")
        candidate = re.split(
            r"\b(?:for\s+(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|a few|a couple of|several|around)\s+"
            r"(?:hours?|days?|weeks?|months?|years?)|since\s+(?:yesterday|today|last night|this morning|\w+day))\b",
            candidate, maxsplit=1, flags=re.I,
        )[0].strip(" ,;.")
        if len(candidate) >= 2 and not _QUESTION_CUES.search(candidate):
            if prefix_mode:
                original_prefix = match.group(1).strip()
                return f"{original_prefix[0].upper() + original_prefix[1:]} {candidate}"[:240]
            return candidate[:240]
    # Natural symptom reports that do not use "I have", e.g. "my head is spinning".
    direct_symptom_patterns = [
        r"my head hurts", r"my head is hurting", r"my head is spinning", r"head is spinning", r"the room is spinning", r"room is spinning",
        r"my stomach hurts", r"my stomach is hurting", r"my belly hurts", r"my belly is hurting",
        r"my back hurts", r"my back is hurting", r"my back aches", r"my neck hurts", r"my neck is hurting",
        r"my throat hurts", r"my throat is hurting", r"my throat is sore", r"my stomach is upset", r"my stomach feels upset",
        r"my ears hurt", r"my ear hurts", r"my eye hurts", r"my eyes hurt", r"my joints hurt", r"my joints ache",
        r"body aches", r"my body aches", r"my whole body hurts", r"body is paining",
        r"i feel dizzy", r"i feel weak", r"i feel feverish", r"i feel nauseous", r"i feel sick",
        r"i am not feeling well", r"i don't feel well", r"i do not feel well", r"i am unwell",
    ]
    for pattern in direct_symptom_patterns:
        match = re.search(rf"\b(?:{pattern})\b", text, re.I)
        if match and not _QUESTION_CUES.search(match.group(0)):
            return match.group(0).strip()[:240]
    # A bare symptom or an answer such as "fever for two days" is still a valid
    # response to the problem question. Do not invent a diagnosis; only canonicalize
    # a compact phrase that contains a known symptom.
    bare_symptoms = [
        (r"(?:a\s+)?fever|favour|favor|bukhar|bukhaar|તાવ|બુખાર|बुखार", "fever"),
        (r"(?:a\s+)?headache|head pain|head ache|માથાનો દુખાવો|માથું દુખે|सिर दर्द|सर दर्द", "headache"),
        (r"(?:a\s+)?cough|khansi|khaansi|udharas|ઉધરસ|ખાંસી|खांसी|खाँसी", "cough"),
        (r"(?:a\s+)?cold|shardi|sardi|શરદી|जुकाम|सर्दी", "cold"),
        (r"stomach pain|stomach ache|abdominal pain|પેટમાં દુખાવો|પેટ દુખે|पेट दर्द|पेट में दर्द", "stomach pain"),
        (r"chest pain|chest ache|છાતીમાં દુખાવો|છાતીમાં દુખે|सीने में दर्द", "chest pain"),
        (r"back pain|backache|પીઠમાં દુખાવો|कमर दर्द|पीठ में दर्द", "back pain"),
        (r"toothache|tooth pain|દાંતમાં દુખાવો|दांत दर्द|दाँत में दर्द", "toothache"),
        (r"dizziness|dizzy|ચક્કર|चक्कर", "dizziness"),
        (r"gas problem|gastric problem|પેટમાં ગેસ|गैस की समस्या|पेट में गैस", "gas and stomach discomfort"),
        (r"vomiting|nausea|ઉલટી|ઉબકા|उल्टी|जी मिचलाना", "nausea or vomiting"),
        (r"general check ?up|routine check ?up|જનરલ ચેકઅપ|सामान्य जांच|सामान्य जाँच", "general checkup"),
    ]
    lower = text.casefold()
    for symptom_pattern, canonical in bare_symptoms:
        if re.search(rf"(?:^|[,;]\s*|\band\s+)(?:{symptom_pattern})(?:$|\s+(?:for|since|from|around|about|approximately)\b|[,;.!?])", lower, re.I):
            if _QUESTION_CUES.search(text):
                continue
            prefix = "I need a general checkup" if canonical == "general checkup" else f"I have {canonical}"
            return prefix
    return None


def _extract_duration(text: str) -> str | None:
    localized = {
        "be divas thi": "for two days", "be divas": "for two days", "2 divas thi": "for two days",
        "do din se": "for two days", "do din": "for two days", "2 din se": "for two days",
        "tran divas thi": "for three days", "tran divas": "for three days", "teen din se": "for three days",
        "ek hafta se": "for one week", "ek athvadiya thi": "for one week",
        "aaje thi": "since today", "aaj se": "since today", "gai kale thi": "since yesterday", "gaikale thi": "since yesterday", "kal se": "since yesterday",
        "બે દિવસથી": "for two days", "બે દિવસ": "for two days", "ત્રણ દિવસથી": "for three days", "એક અઠવાડિયાથી": "for one week", "આજથી": "since today", "ગઈકાલથી": "since yesterday", "ગઇકાલથી": "since yesterday",
        "दो दिन से": "for two days", "दो दिन": "for two days", "तीन दिन से": "for three days", "एक हफ्ते से": "for one week", "आज से": "since today", "कल से": "since yesterday",
    }
    norm_key = normalize_text(text).casefold().strip(" .,!?")
    if norm_key in localized:
        return localized[norm_key]
    for phrase, canonical in sorted(localized.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(re.escape(phrase), norm_key, re.I):
            return canonical
    patterns = [
        r"\b(?:the symptoms started|it started|this started|symptoms started|it began|this began|it has been happening|it has lasted)\s+(.+)",
        r"\b(?:i've had|i have had|i've been feeling this for|i have been feeling this for|it has been|i've been sick for|i have been sick for)\s+(.+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.I)
        if m:
            value = _trim_clause(m.group(1), max_len=100)
            if value:
                return value
    # Also find a duration attached to a recognized symptom sentence.
    m = re.search(
        r"\b((?:for\s+)?(?:a few|a couple of|several|\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)\s+"
        r"(?:minutes?|hours?|days?|weeks?|months?|years?)|since\s+(?:yesterday|today|last night|this morning|last week|last month|\w+day)|"
        r"today|yesterday|this morning|last night|last week|last month|for years|for months|for weeks|for days)\b",
        text, re.I,
    )
    if m and _extract_problem(text):
        return normalize_text(m.group(1))
    # Field-specific duration answer may contain approximate/grouping words such as
    # "around a week", "from two days", or "almost three months".
    standalone_pattern = (
        r"(?:(?:for|since|from|about|around|approximately|nearly|almost|roughly|over|more than)\s+)?"
        r"(?:a few|a couple of|several|\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)\s+"
        r"(?:minutes?|hours?|days?|weeks?|months?|years?|decades?)"
        r"|since\s+(?:yesterday|today|last night|this morning|last week|last month|last year|childhood|birth|\w+day)"
        r"|(?:today|yesterday|this morning|last night|last week|last month|for years|for months|for weeks|for days|a while|quite a while|recently|just started|it just started)"
    )
    standalone = re.fullmatch(standalone_pattern, text.strip(), re.I)
    if standalone:
        return normalize_text(text)
    # Multilingual spoken-duration variants not captured by the generic English rules.
    local_duration = {
        "lagbhag ek hafta": "for about one week", "lagbhag ek hafta se": "for about one week",
        "lagbhag ek mahina": "for about one month", "thoda divas thi": "for a few days",
        "thoda time se": "for some time", "thode time se": "for some time", "do hafte se": "for two weeks", "do hafton se": "for two weeks",
        "ketlak divaso thi": "for several days", "હમણાંથી": "since recently",
        "થોડા દિવસથી": "for a few days", "થોડા દિવસો થી": "for a few days", "છેલ્લા બે દિવસથી": "for two days",
        "છેલ્લાં બે દિવસથી": "for two days", "છેલ્લા ત્રણ દિવસથી": "for three days", "છેલ્લાં ત્રણ દિવસથી": "for three days",
        "છેલ્લા ચાર દિવસથી": "for four days", "છેલ્લા પાંચ દિવસથી": "for five days",
        "पिछले दो हफ्तों से": "for two weeks", "दो हफ्ते से": "for two weeks", "दो हफ़्ते से": "for two weeks",
        "पिछले तीन दिनों से": "for three days", "पिछले चार दिनों से": "for four days", "पिछले पांच दिनों से": "for five days",
        "कई दिनों से": "for several days", "कुछ समय से": "for some time",
        "लगभग एक हफ्ते से": "for about one week", "लगभग एक महीने से": "for about one month",
    }
    if normalize_text(text).casefold() in local_duration:
        return local_duration[normalize_text(text).casefold()]
    return None


def _extract_name(text: str) -> str | None:
    patterns = [
        r"\b(?:the patient's full name is|the patient's name is|the patient name is|patient name is|my full name is|my name is|full name is|name is|my name's|name's|you can call me|please call me)\s+(.+)",
        r"\b(?:mera|meri|mere)\s+(?:pura\s+)?naam\s+(.+?)(?:\s+(?:hai|he|hain))?$",
        r"\b(?:maru|marun)\s+(?:puru\s+)?naam\s+(.+?)(?:\s+(?:che|chhe|6))?$",
        r"(?:मेरा|मेरी|मेरे)\s+(?:पूरा\s+)?नाम\s+(.+?)(?:\s+है)?$",
        r"(?:મારું|મારુ)\s+(?:પૂરું\s+)?નામ\s+(.+?)(?:\s+છે)?$",
        r"\b(?:i am|i'm|this is|it's)\s+([^,;!?]+?)(?=\s*(?:,|;|$|\band\s+(?:my\b|i\s+(?:have|am|need|want|would)\b)))",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.I)
        if not m:
            continue
        value = _trim_clause(m.group(1), max_len=100)
        value = re.sub(r"^(?:called|named)\s+", "", value, flags=re.I)
        value = re.sub(r"\s+(?:hai|he|hain|che|chhe|6|છે|है)$", "", value, flags=re.I)
        # Cut at subsequent labelled fields; do not swallow number/date/time details.
        value = re.split(r"\s+(?:and\s+)?(?:my\s+(?:mobile|phone|contact|appointment)|appointment\s+(?:date|time)|મારો\s+નંબર|મોબાઇલ\s+નંબર|मेरा\s+नंबर|मोबाइल\s+नंबर|on\s+(?:today|tomorrow|\w+day|\d))\b", value, maxsplit=1, flags=re.I)[0].strip(" ,;.")
        # Permit Unicode letters AND combining marks. Gujarati/Hindi vowel signs
        # are often Unicode category M, not isalpha(); rejecting them lost valid names.
        if not value or len(value) > 100 or not all(unicodedata.category(ch)[0] in {"L", "M"} or ch in " .'-" for ch in value):
            continue
        tokens = re.findall(r"[^\W\d_]+(?:['-][^\W\d_]+)*", value, flags=re.UNICODE)
        if not tokens or len(tokens) > 6:
            continue
        low = value.casefold()
        if re.match(r"^(?:having|feeling|suffering|experiencing|not|sure|going|looking|trying|calling|asking|here|available|mujhe|mane|મને|मुझे|what|when|where|why|how|my first visit|first visit|first time|the first visit)\b", low):
            continue
        if not _QUESTION_CUES.search(value):
            return value
    return None


def _valid_unlabelled_name(text: str) -> str | None:
    """Accept a plausible name only when the active field is the patient name."""
    value = normalize_text(text).strip(" .,!?:;\"'")
    if not value or len(value) > 100 or any(ch.isdigit() for ch in value):
        return None
    if not all(unicodedata.category(ch)[0] in {"L", "M"} or ch in " .'-" for ch in value):
        return None
    low = value.casefold()
    rejected = {
        "yes", "no", "yeah", "yep", "okay", "ok", "fine", "maybe", "not sure", "i don't know",
        "dont know", "tomorrow", "today", "yesterday", "fever", "cough", "headache", "pain",
        "gas", "dizziness", "weakness", "vomiting", "no preference", "any doctor", "first time",
        "પહેલી વાર", "હા", "ના", "નહીં", "તાવ", "ખાંસી", "दर्द", "बुखार", "हाँ", "नहीं",
    }
    if low in rejected or _QUESTION_CUES.search(value):
        return None
    # Exclude complete sentences/instructional responses while allowing single names.
    if re.match(r"^(?:i |my |the |what |when |where |why |how |can |could |would |please |book |schedule |appointment )", low):
        return None
    words = value.split()
    if not 1 <= len(words) <= 6:
        return None
    # A lone short symptom / date / yes-no fragment should not be stored as a name.
    if len(words) == 1 and (low in _COMMON_NON_NAME_WORDS or len(value) < 2):
        return None
    return value


_COMMON_NON_NAME_WORDS = {
    "fever", "cough", "cold", "pain", "headache", "stomach", "dizzy", "dizziness", "weak", "sick",
    "today", "tomorrow", "yesterday", "morning", "afternoon", "evening", "yes", "no", "okay", "fine",
    "problem", "appointment", "doctor", "hospital", "clinic", "later", "maybe", "unknown",
}


_WORD_DIGITS = {
    "zero": "0", "oh": "0", "o": "0", "shunya": "0", "shoonya": "0", "sifar": "0", "शून्य": "0", "शुन्य": "0", "સૂન્ય": "0", "શૂન્ય": "0", "શૂન્યં": "0",
    "one": "1", "won": "1", "ek": "1", "aik": "1", "एक": "1", "એક": "1", "ઇક": "1",
    "two": "2", "to": "2", "too": "2", "do": "2", "दो": "2", "દો": "2", "બે": "2",
    "three": "3", "tree": "3", "teen": "3", "tin": "3", "tran": "3", "तीन": "3", "ત્રણ": "3", "તીન": "3",
    "four": "4", "for": "4", "fore": "4", "char": "4", "chaar": "4", "चार": "4", "ચાર": "4",
    "five": "5", "panch": "5", "paanch": "5", "पांच": "5", "पाँच": "5", "પાંચ": "5",
    "six": "6", "chhe": "6", "che": "6", "chha": "6", "chhah": "6", "छह": "6", "छः": "6", "છ": "6", "છે": "6", "છહ": "6",
    "seven": "7", "saat": "7", "sat": "7", "सात": "7", "સાત": "7",
    "eight": "8", "ate": "8", "aath": "8", "आठ": "8", "આઠ": "8",
    "nine": "9", "nau": "9", "nao": "9", "nav": "9", "नौ": "9", "નવ": "9",
}
_WORD_TENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
              "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
              "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
              "eighty": 80, "ninety": 90}


def _spoken_digits(text: str) -> str:
    # Split on whitespace rather than ``\w``: Python's regular-expression word
    # classes can split Gujarati vowel signs/combining marks into separate tokens.
    # Spoken digits are commonly separated by spaces, so preserve each Unicode word.
    normalized = unicodedata.normalize("NFKC", str(text or "")).lower()
    tokens: list[str] = []
    for chunk in re.split(r"\s+", normalized.strip()):
        chunk = chunk.strip(".,!?;:()[]{}\"'")
        if not chunk:
            continue
        # Speech recognizers sometimes hyphenate digit groups (e.g. "nine-eight").
        tokens.extend(part for part in re.split(r"[-–—]", chunk) if part)
    digits: list[str] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token.isdigit():
            digits.extend(token)
            idx += 1
            continue
        if token in _WORD_DIGITS:
            digits.append(_WORD_DIGITS[token])
            idx += 1
            continue
        # Handle grouped spoken numbers such as "ninety eight seventy six".
        if token in _WORD_TENS and _WORD_TENS[token] >= 20:
            n = _WORD_TENS[token]
            if idx + 1 < len(tokens) and tokens[idx + 1] in _WORD_DIGITS and _WORD_DIGITS[tokens[idx + 1]] != "0":
                n += int(_WORD_DIGITS[tokens[idx + 1]])
                idx += 1
            digits.extend(str(n))
            idx += 1
            continue
        if token in _WORD_TENS and _WORD_TENS[token] < 20:
            digits.extend(str(_WORD_TENS[token]))
            idx += 1
            continue
        # Ignore grouping filler words only inside an explicitly labelled phone segment.
        if token in {"and", "pause", "then"}:
            idx += 1
            continue
        # Stop at a new semantic clause to avoid capturing unrelated numbers after the phone.
        if token in {"appointment", "tomorrow", "today", "doctor", "clinic", "hospital", "problem", "fever", "headache"}:
            break
        idx += 1
    return "".join(digits)


def _extract_phone(text: str, *, allow_unlabelled: bool = False) -> str | None:
    # Supports English, Romanized Hindi/Gujarati and native-script phone labels.
    marker = re.search(
        r"(?:\b(?:my\s+)?(?:mobile|phone|contact|cell|telephone)(?:\s+number)?\b|"
        r"(?:मेरा\s+)?(?:मोबाइल\s+(?:नंबर|नम्बर)|फोन\s+नंबर|नंबर)|"
        r"(?:મારો\s+)?(?:મોબાઇલ\s+નંબર|ફોન\s+નંબર|નંબર)|"
        r"\b(?:mera|maro|maru)\s+(?:mobile\s+)?number\b)", text, re.I,
    )
    if not marker and not allow_unlabelled:
        return None
    tail = text[marker.end():] if marker else text
    tail = re.sub(r"^\s*(?:is|it's|it is|as follows|goes|number is|hai|he|che|chhe|છે|है)(?=\s|$)", " ", tail, flags=re.I)
    tail = re.split(r"(?:\b(?:and\s+)?(?:my\s+(?:full\s+)?name|my appointment|appointment date|appointment time|what|where|when|why|how)\b|(?:મારું\s+નામ|મારી\s+તારીખ|मेरा\s+नाम|मेरी\s+तारीख))", tail, maxsplit=1, flags=re.I)[0]
    tail = "".join(str(unicodedata.digit(ch)) if ch.isdecimal() else ch for ch in tail)
    actual = "".join(re.findall(r"\d", tail))
    if len(actual) in {10, 11, 12}:
        if len(actual) == 12 and actual.startswith("91"):
            actual = actual[2:]
        elif len(actual) == 11 and actual.startswith("0"):
            actual = actual[1:]
        if len(actual) == 10:
            return actual
    words = _spoken_digits(tail)
    if len(words) == 12 and words.startswith("91"):
        words = words[2:]
    elif len(words) == 11 and words.startswith("0"):
        words = words[1:]
    return words if len(words) == 10 else None



def _extract_visit(text: str) -> str | None:
    low = text.casefold().replace("’", "'")
    negatives = (
        r"\b(?:never been to|have never visited|haven't visited|have not visited|first time at|my first visit|"
        r"i have not been here before|i haven't been here before|i haven't visited this hospital)\b",
        r"\bno,?\s+i\s+(?:haven't|have not)\s+(?:been|visited)\b",
    )
    positives = (
        r"\b(?:i've been to|i have been to|i've visited|i have visited|i visited|i've come to|i have come to)\s+(?:this\s+)?hospital\b",
        r"\b(?:i have visited this hospital before|i've visited this hospital before|i have been here before|i visited here before)\b",
    )
    if any(re.search(p, low) for p in negatives):
        return "No"
    if any(re.search(p, low) for p in positives):
        return "Yes"
    return None


def _extract_doctor(text: str) -> tuple[str | None, str | None]:
    """Extract doctor preference across English, Hindi, Gujarati and Romanized speech."""
    low = text.casefold().replace("’", "'")
    no_pref_phrases = (
        "any doctor is fine", "any available doctor", "no doctor preference", "no preference",
        "whoever is available", "doesn't matter which doctor", "does not matter which doctor",
        "any doctor is okay", "any doctor will do", "anyone is fine",
        "koi bhi doctor chalega", "koi bhi doctor chalega", "koi bhi chalega", "koi pan doctor chale",
        "koi pan doctor chalega", "કોઈપણ ડૉક્ટર ચાલશે", "કોઈ પણ ડૉક્ટર ચાલશે", "કોઇપણ ડોક્ટર ચાલશે",
        "કોઈપણ ડૉક્ટર", "કોઈ પણ ડૉક્ટર", "કોઈપણ ચાલશે", "કોઈ પણ ચાલશે",
        "कोई भी डॉक्टर चलेगा", "कोई भी डॉक्टर चलेंगे", "किसी भी डॉक्टर से काम चलेगा", "किसी भी डॉक्टर से काम चल जाएगा",
        "कोई भी चलेगा", "कोई भी डॉक्टर", "किसी भी डॉक्टर", "कोई भी",
    )
    if any(phrase in low for phrase in no_pref_phrases):
        return "No", "No preference"

    # Patients often answer the yes/no doctor-preference question with the name only,
    # e.g. "Doctor Patel please" or simply "Dr Shah".
    direct_name = re.fullmatch(r"\s*(?:dr\.?|doctor)\s+(.+?)(?:\s+(?:please|sir|saheb|ji))?[.!]?\s*", text, re.I)
    if direct_name:
        candidate = _trim_clause(direct_name.group(1), max_len=70).strip(" .,!?:;")
        candidate = re.sub(r"\s+(?:please|sir|saheb|ji)$", "", candidate, flags=re.I).strip()
        if candidate.casefold() not in {"available", "any", "please", "unknown", "not sure", "no preference"}:
            if any(unicodedata.category(ch)[0] in {"L", "M"} for ch in candidate):
                return "Yes", f"Dr {candidate}".strip()

    patterns = [
        # English and translated native-language phrases; allow Unicode doctor names.
        r"\b(?:i would like|i'd like|i want|please book me with|book me with|i prefer|my preferred doctor is|doctor preference is)\s+(?:to see\s+)?(dr\.?|doctor)\s+([^,;!?]{2,90})",
        r"\b(?:my preferred doctor is|the doctor is|doctor name is|i would like to see|i want to see|i'd like to see)\s+(dr\.?|doctor)\s+([^,;!?]{2,90})",
        r"\b(?:my preferred doctor is|doctor name is)\s+([^,;!?]{2,90})",
        # Native-script phrases that might not be transliterated by speech recognition.
        r"(?:મને|મારે)\s+(?:ડૉક્ટર|ડોક્ટર)\s+(.{2,70}?)\s+(?:જોઈએ|જોઇએ|જોયે|ગમે છે)$",
        r"मुझे\s+(?:डॉक्टर|डॉ\.?)\s*(.{2,70}?)\s+चाहिए$",
        r"(?:mane|mare)\s+(?:doctor|doktar)\s+(.{2,70}?)\s+(?:joiye|joie|joye)$",
    ]
    for idx, pattern in enumerate(patterns):
        m = re.search(pattern, text, re.I)
        if not m:
            continue
        if idx in {0, 1}:
            title, name_raw = m.group(1), m.group(2)
            name_raw = re.split(
                r"\s+(?:on\s+(?:today|tomorrow|\w+day|\d)|at\s+\d|for\s+my appointment|and\s+my|appointment\s+(?:date|time))\b",
                name_raw, maxsplit=1, flags=re.I,
            )[0]
            name = f"{title.replace('.', '')} {name_raw}".strip()
        elif idx == 2:
            name = m.group(1)
        else:
            name = f"Dr {m.group(1)}".strip()
        name = _trim_clause(name, max_len=80).strip(" .,!?:;'\"")
        # Remove trailing polite phrases and ensure the extracted value looks like a name.
        name = re.sub(r"\s+(?:please|thank you|જો જોઈએ તો|કૃપા કરીને)$", "", name, flags=re.I).strip()
        if name and name.casefold() not in {"available", "any", "not sure", "unknown", "no preference"}:
            if all(unicodedata.category(ch)[0] in {"L", "M", "N"} or ch in " .'-" for ch in name):
                return "Yes", name
    if re.search(r"\b(?:i want|i'd like|i would like|i prefer|please book me with)\s+(?:a\s+)?(?:specific|particular) doctor\b", low):
        return "Yes", None
    if re.search(r"(?:મને|મારે)\s+(?:કોઈ ખાસ|કોઇ ખાસ|ચોક્કસ)\s+(?:ડૉક્ટર|ડોક્ટર)\s+જોઈએ", text, re.I):
        return "Yes", None
    return None, None


def _extract_date(text: str, *, allow_unlabelled: bool = False, suppress_time_only: bool = False) -> str | None:
    patterns = [
        rf"\b(?:my appointment date is|appointment date is|date for (?:the )?appointment is|my preferred date is|"
        rf"please book (?:me )?(?:for|on)|book (?:me )?(?:for|on)|appointment (?:for|on))\s+({_DATE_TOKEN})",
        rf"\b(?:i want an appointment|i need an appointment|i'd like an appointment|i would like an appointment|"
        rf"i need to book|i want to book|i'd like to book|i would like to book|can i book|could i book|"
        rf"i'd like to come in|i would like to come in|i can come in)\s+(?:for\s+|on\s+)?({_DATE_TOKEN})",
        rf"\b(?:change|move|reschedule)\s+(?:my\s+)?appointment\s+(?:date\s+)?(?:to|for|on)\s+({_DATE_TOKEN})",
        rf"\b(?:appointment is|appointment will be|schedule me|reserve me)\s+(?:for\s+|on\s+)?({_DATE_TOKEN})",
    ]
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return _trim_clause(m.group(1), max_len=80)
    # Natural request fragments: "please book tomorrow at 10 AM" or "I'd prefer Friday".
    appointment_context = re.search(r"\b(?:appointment|book(?:ing)?|schedule|reserve|come(?:\s+in)?|see\s+(?:the\s+)?(?:doctor|dr\.?\s+[A-Za-z])|visit\s+(?:the\s+)?doctor|i\s+want\s+to\s+see|i'd\s+like\s+to\s+see|i\s+would\s+like\s+to\s+see|i\s+prefer|i'd\s+prefer|i\s+would\s+prefer)\b", text, re.I)
    if appointment_context:
        m = re.search(rf"\b({_DATE_TOKEN})\b", text, re.I)
        if m:
            # Do not extract a date from a clinic information question.
            if not _QUESTION_CUES.search(text) or re.search(r"\b(?:i want|i need|i'd like|i would like|book|schedule|reserve)\b", text, re.I):
                return _trim_clause(m.group(1), max_len=80)
    if allow_unlabelled:
        cleaned = normalize_text(text).strip(" .,!?")
        if suppress_time_only and re.fullmatch(
            rf"(?:at\s+)?(?:\d{{1,2}}(?::\d{{2}})?(?:\s*(?:a\.?m\.?|p\.?m\.?))?|{_TIME_TOKEN})",
            cleaned, re.I,
        ):
            return None
        # Accept a complete date phrase, not an arbitrary number embedded in an
        # ISO date or a time phrase. This avoids reading 2026-10-18 as day "10".
        full_date = re.fullmatch(rf"(?:on\s+|for\s+|the\s+)?({_DATE_TOKEN})", cleaned, re.I)
        if full_date:
            return _trim_clause(full_date.group(1), max_len=80)
        # During the date question, a natural combined answer may include local
        # time-of-day wording after the date (e.g. "tomorrow in the morning").
        # Keep the leading, unambiguous date and let the time extractor handle
        # the rest of the same utterance.
        date_prefix = re.match(rf"(?:on\s+|for\s+|the\s+)?({_DATE_TOKEN})(?=\s|$)", cleaned, re.I)
        if date_prefix:
            return _trim_clause(date_prefix.group(1), max_len=80)
        date_and_time = re.fullmatch(rf"(?:on\s+|for\s+)?({_DATE_TOKEN})\s+at\s+({_TIME_TOKEN})", cleaned, re.I)
        if date_and_time:
            return _trim_clause(date_and_time.group(1), max_len=80)
    return None


def _extract_time(text: str, *, allow_unlabelled: bool = False) -> str | None:
    # Use narrow patterns: a preferred doctor sentence must not be mistaken for a time.
    patterns = [
        r"\b(?:my appointment time is|appointment time is|preferred time is|time for (?:the )?appointment is)\s+(.+)",
        rf"\b(?:i prefer|i'd prefer|i would prefer)\s+({_TIME_TOKEN})\b",
        rf"\bat\s+({_TIME_TOKEN})\b",
        rf"\b(?:book|schedule|reserve)(?:\s+me)?\b.{{0,100}}?\b(?:for|on)\s+{_DATE_TOKEN}\s+at\s+({_TIME_TOKEN})",
        rf"\b(?:appointment|consultation|doctor visit)\b.{{0,80}}?\b(?:on|for)\s+{_DATE_TOKEN}\s+at\s+({_TIME_TOKEN})",
    ]
    appointment_context = bool(re.search(
        r"\b(?:appointment|book|schedule|reserve|preferred time|i prefer|i'd prefer|i would prefer|consultation|doctor visit)\b",
        text, re.I,
    ))
    for index, pattern in enumerate(patterns):
        m = re.search(pattern, text, re.I)
        if not m:
            continue
        # The generic "at TIME" pattern is only safe with booking context or
        # when the current field explicitly expects a time.
        if index == 2 and not (appointment_context or allow_unlabelled):
            continue
        value = _trim_clause(m.group(m.lastindex or 1), max_len=70)
        value = re.split(r"\b(?:and then|and my name|my mobile|my phone|my contact|the clinic|the hospital|because|but)\b", value, maxsplit=1, flags=re.I)[0].strip(" ,;.")
        if re.search(r"\b(?:am|pm|morning|afternoon|evening|tonight|noon|midnight|o'clock|\d{1,2}:\d{2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", value, re.I):
            return value
    if allow_unlabelled:
        # The caller passes the currently active booking step, so a bare time is safe.
        cleaned = normalize_text(text).strip(" .,!?")
        if re.fullmatch(rf"(?:at\s+)?{_TIME_TOKEN}", cleaned, re.I):
            return cleaned
        # For a combined date answer such as "tomorrow at 10 AM", only take the
        # time after a date phrase. A question about clinic hours will not match
        # this path because that phrase contains no appointment date + at-time form.
        m = re.search(rf"\b(?:today|tomorrow|day after tomorrow|(?:next\s+)?\w+day|\d{{1,2}}(?:st|nd|rd|th)?(?:\s+{_MONTH_WORD})?)\s+at\s+({_TIME_TOKEN})\b", cleaned, re.I)
        if m:
            return m.group(1)
    return None


def _extract_time_flexibility(text: str) -> str | None:
    low = text.casefold().replace("’", "'")
    if re.search(r"\b(?:another time is fine|any other time|i can come at another time|i am flexible|i'm flexible|any time that day works|yes,? another time|another time works)\b", low):
        return "Yes"
    if re.search(r"\b(?:only that time|only this time|i cannot change the time|can't change the time|i am not flexible|i'm not flexible|no,? only that time)\b", low):
        return "No"
    return None


def analyze_utterance(text: str, current_step: str | None = None) -> NLPResult:
    """Classify a natural-language turn and extract high-confidence OPD fields.

    current_step enables extraction of unlabelled date/time answers such as
    "tomorrow at ten AM" without making question answering depend on a model call.
    """
    raw = normalize_text(text)
    if not raw:
        return NLPResult("empty", {}, 0.0, [], ["empty utterance"], {})

    # Normalize commonly spoken Gujarati/Hindi answer phrases to canonical English
    # while retaining the raw utterance for duration and mixed-detail extraction.
    normalized = normalize_multilingual_utterance(raw)
    if current_step:
        # Normalize against the original transcript so Gujarati/Hindi time/date labels
        # are not partially translated before the field-specific parser sees them.
        active_normalized = normalize_answer_for_step(raw, current_step)
        # Never collapse a natural sentence to a single slot when it explicitly contains
        # multiple booking details (e.g. doctor + date + time or symptom + duration).
        has_multiple_fields = bool(re.search(
            r"\b(?:my\s+(?:full\s+)?name|my\s+(?:mobile|phone|contact)|appointment\s+(?:date|time)|my\s+appointment|"
            r"i\s+want\s+to\s+see\s+(?:dr\.?|doctor)|i'd\s+like\s+to\s+see\s+(?:dr\.?|doctor)|"
            r"my\s+preferred\s+doctor|doctor\s+name\s+is)\b",
            raw + " " + normalized, re.I,
        )) or (current_step == "specific_doctor" and _extract_doctor(raw)[1] is not None) or bool(_extract_problem(raw) and _extract_duration(raw))
        if not has_multiple_fields:
            # On a date/time turn, keep global date translations (e.g.
            # "આવતીકાલે" -> "tomorrow") intact when the same sentence also
            # contains a localized time. The field-specific time candidate is
            # extracted separately below from the original transcript.
            if current_step in {"date", "time"} and normalized != raw:
                pass
            else:
                normalized = active_normalized

    slots: dict[str, str] = {}
    reasons: list[str] = []
    slot_confidence: dict[str, float] = {}

    extractors = [
        ("problem", _extract_problem),
        ("symptom_duration", _extract_duration),
        ("first_visit", _extract_visit),
        ("patient_name", _extract_name),
        ("phone", _extract_phone),
    ]
    for key, extractor in extractors:
        # Duration can be attached to a symptom in any language, so inspect both
        # the original transcript and its canonicalized version.
        if key == "symptom_duration":
            value = extractor(raw) or extractor(normalized)
        elif key == "phone":
            value = _extract_phone(raw, allow_unlabelled=(current_step == "phone")) or _extract_phone(normalized, allow_unlabelled=(current_step == "phone"))
        else:
            value = extractor(normalized)
        if value:
            slots[key] = value
            reasons.append(f"explicit_{key}")
            slot_confidence[key] = 0.93 if key in {"phone", "first_visit"} else 0.88

    if current_step == "name" and "patient_name" not in slots:
        # When the patient gives their name and another detail in one turn, isolate
        # the name clause first (e.g. "રિયા પટેલ અને મારો નંબર ...").
        name_fragment = re.split(
            r"(?:,|;|\s+and\s+my\s+|\s+my\s+(?:mobile|phone|contact)|મારો\s+(?:મોબાઇલ|નંબર)|મારું\s+નામ|मेरा\s+(?:मोबाइल|नंबर)|मोबाइल\s+नंबर)",
            raw, maxsplit=1, flags=re.I,
        )[0]
        plain_name = _valid_unlabelled_name(normalize_answer_for_step(name_fragment, "name"))
        if plain_name:
            slots["patient_name"] = plain_name
            reasons.append("unlabelled_name_in_name_step")
            slot_confidence["patient_name"] = 0.82

    doctor_choice, doctor_name = _extract_doctor(normalized)
    if doctor_choice:
        slots["specific_doctor"] = doctor_choice
        reasons.append("explicit_doctor_preference")
        slot_confidence["specific_doctor"] = 0.92
    if doctor_name:
        slots["preferred_doctor"] = doctor_name
        reasons.append("explicit_doctor_name")
        slot_confidence["preferred_doctor"] = 0.86

    # Unlabelled dates are accepted only when the current slot is date/time and
    # the utterance does not look like a side question (e.g. "what time is available tomorrow?").
    questionish = bool(re.match(r"\s*(?:what|when|where|why|who|which|how|can|could|would|do|does|did|is|are|will|should|may)\b", raw, re.I))
    booking_intent = bool(re.search(r"\b(?:i want|i need|i'd like|i would like|please book|book me|schedule|reserve|appointment date|appointment time)\b", raw, re.I))
    allow_date = (current_step in {"date", "time"} and not questionish) or (booking_intent and not questionish) or bool(re.search(r"\b(?:appointment date is|my appointment date is|date for the appointment is|book me for|schedule me for|reserve me for)\b", raw, re.I))
    appointment_date = _extract_date(normalized, allow_unlabelled=allow_date, suppress_time_only=(current_step == "time"))
    if appointment_date:
        slots["appointment_date"] = appointment_date
        reasons.append("appointment_date_context")
        slot_confidence["appointment_date"] = 0.87

    allow_time = (current_step in {"date", "time"} and not questionish) or (booking_intent and not questionish) or bool(re.search(r"\b(?:appointment time is|my appointment time is|preferred time is|time for the appointment is)\b", raw, re.I))
    appointment_time = _extract_time(normalized, allow_unlabelled=allow_time)
    if not appointment_time:
        # Field-specific normalization can extract a clear Gujarati/Hindi/Romanized
        # appointment time from an earlier booking answer without changing the rest
        # of the utterance. Do not mistake an unrelated symptom/medicine time for
        # the requested appointment time unless the patient gives booking context.
        has_booking_time_context = current_step in {"date", "time"} or bool(re.search(
            r"\b(?:appointment|book|booking|schedule|reserve|preferred time|consultation|doctor visit)\b|"
            r"(?:એપોઇન્ટમેન્ટ|અપોઇન્ટમેન્ટ|બુક|મુલાકાત|ડૉક્ટર|डॉक्टर|अपॉइंटमेंट|बुक|मुलाकात)",
            raw, re.I,
        ))
        if has_booking_time_context:
            localized_time = normalize_answer_for_step(raw, "time")
            if localized_time != raw:
                appointment_time = localized_time
    if appointment_time:
        slots["appointment_time"] = appointment_time
        reasons.append("appointment_time_context")
        slot_confidence["appointment_time"] = 0.85

    flexibility = _extract_time_flexibility(normalized)
    if flexibility:
        slots["time_flexible"] = flexibility
        reasons.append("explicit_time_flexibility")
        slot_confidence["time_flexible"] = 0.88

    # Keep the original language in the classifier so the NLU does not lose local
    # question wording during translation/canonicalization.
    has_question = bool(_QUESTION_CUES.search(raw) or "?" in raw)
    if has_question and slots:
        intent, confidence = "mixed_question_and_booking_details", 0.90
    elif has_question:
        intent, confidence = "patient_question", 0.86
    elif slots:
        intent, confidence = "booking_slot_fill", min(0.99, 0.84 + 0.03 * len(slots))
    else:
        intent, confidence = "unclassified", 0.35
    return NLPResult(intent, slots, confidence, sorted(slots), reasons, slot_confidence)
