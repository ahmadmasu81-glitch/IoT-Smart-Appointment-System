"""Conservative multilingual normalization for English, Hindi and Gujarati OPD answers.

This is a local, deterministic normalization layer used before field validation.
It intentionally changes only common, unambiguous phrases for the active booking field;
uncertain phrases are left untouched so Gemini can ask a clarification.
"""
from __future__ import annotations
import re
import unicodedata

_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    return _SPACE.sub(" ", value.replace("’", "'").replace("‘", "'")).strip()


def _key(text: str) -> str:
    value = clean_text(text).casefold()
    value = re.sub(r"[^\w\u0900-\u097f\u0a80-\u0aff']+", " ", value, flags=re.UNICODE)
    return _SPACE.sub(" ", value).strip(" '")


# Complete phrase variants only: avoid translating arbitrary text or patient names.
_EXACT_SYMPTOMS = {
    # Fever
    "favour": "I have a fever", "favor": "I have a fever", "bukhar": "fever", "bukhaar": "fever",
    "mujhe bukhar hai": "I have a fever", "mujhe bukhaar hai": "I have a fever", "mujhe tez bukhar hai": "I have a fever",
    "bukhar ho raha hai": "I have a fever", "i am feverish": "I have a fever", "fever aa raha hai": "I have a fever",
    "mane tav che": "I have a fever", "mane taav che": "I have a fever", "mne tav che": "I have a fever",
    "mane taav aavyo che": "I have a fever", "mane taav aavyo chhe": "I have a fever",
    "મને તાવ છે": "I have a fever", "મને તાવ આવ્યો છે": "I have a fever", "તાવ": "fever", "તાવ છે": "I have a fever",
    "मुझे बुखार है": "I have a fever", "बुखार है": "I have a fever", "बुखार": "fever",
    # Headache
    "sir dard": "headache", "sar dard": "headache", "mujhe sir dard hai": "I have a headache",
    "mara matha ma dukhavo che": "I have a headache", "mane matha ma dukhavo che": "I have a headache",
    "માથું દુખે છે": "I have a headache", "મને માથાનો દુખાવો છે": "I have a headache", "માથાનો દુખાવો": "headache",
    "मुझे सिर दर्द है": "I have a headache", "मेरा सिर दर्द कर रहा है": "I have a headache", "सिर दर्द": "headache", "सर दर्द": "headache",
    # Stomach pain
    "pet dard": "stomach pain", "pait dard": "stomach pain", "mujhe pet dard hai": "I have stomach pain",
    "mane pet ma dukhavo che": "I have stomach pain", "mane pet dukhe che": "I have stomach pain",
    "પેટમાં દુખે છે": "I have stomach pain", "મને પેટમાં દુખાવો છે": "I have stomach pain", "પેટનો દુખાવો": "stomach pain",
    "मुझे पेट दर्द है": "I have stomach pain", "पेट में दर्द है": "I have stomach pain", "पेट दर्द": "stomach pain",
    # Cough / cold
    "khansi": "cough", "khaansi": "cough", "udharas": "cough", "mane udharas che": "I have a cough",
    "મને ઉધરસ છે": "I have a cough", "ઉધરસ": "cough", "મને ખાંસી છે": "I have a cough", "ખાંસી": "cough", "ખાંસી આવે છે": "I have a cough", "मुझे खांसी है": "I have a cough", "मुझे खाँसी है": "I have a cough", "खांसी": "cough", "खाँसी": "cough",
    "sardi": "cold", "shardi": "cold", "mane shardi che": "I have a cold", "મને શરદી છે": "I have a cold", "શરદી": "cold", "मुझे सर्दी है": "I have a cold", "जुकाम": "cold", "सर्दी": "cold",
    # Other frequent symptoms
    "chakkar": "dizziness", "mane chakkar ave che": "I feel dizzy", "મને ચક્કર આવે છે": "I feel dizzy", "ચક્કર": "dizziness", "मुझे चक्कर आते हैं": "I feel dizzy", "चक्कर": "dizziness",
    "kamjori": "weakness", "kamzori": "weakness", "mane kamjori che": "I have weakness", "મને નબળાઈ લાગે છે": "I feel weak", "નબળાઈ": "weakness", "कमजोरी": "weakness", "मुझे कमजोरी है": "I feel weak",
    "ulti": "vomiting", "મને ઉલટી થાય છે": "I have vomiting", "ઉલટી": "vomiting", "उल्टी": "vomiting", "मुझे उल्टी हो रही है": "I am vomiting",
    "saans levama taklif": "breathing problem", "શ્વાસ લેવામાં તકલીફ": "breathing problem", "મને શ્વાસ લેવામાં તકલીફ છે": "I have a breathing problem", "सांस लेने में दिक्कत": "breathing problem", "साँस लेने में तकलीफ": "breathing problem",
    "chhati ma dukhay che": "I have chest pain", "chhati ma dukhavo che": "I have chest pain", "છાતીમાં દુખે છે": "I have chest pain", "છાતીમાં દુખાવો": "chest pain", "सीने में दर्द": "I have chest pain", "छाती में दर्द": "I have chest pain",
    "dant dard": "toothache", "દાંતમાં દુખે છે": "I have tooth pain", "દાંતમાં દુખાવો": "toothache", "दांत दर्द": "toothache", "दाँत में दर्द": "I have tooth pain",
    "body pain": "body pain", "sharir ma dukhavo": "body pain", "શરીરમાં દુખાવો": "body pain", "शरीर में दर्द": "body pain",
    "diabetes": "diabetes", "sugar che": "I have diabetes", "mane sugar che": "I have diabetes", "મને ડાયાબિટીસ છે": "I have diabetes", "મને સુગર છે": "I have diabetes", "मुझे शुगर है": "I have diabetes",
    "blood pressure": "blood pressure", "bp che": "I have high blood pressure", "મને બીપી છે": "I have high blood pressure", "मुझे बीपी है": "I have high blood pressure",
    "general checkup": "I need a general checkup", "general check up": "I need a general checkup", "mara checkup karavvu che": "I need a general checkup", "મારે જનરલ ચેકઅપ કરાવવું છે": "I need a general checkup", "मुझे जनरल चेकअप करवाना है": "I need a general checkup",
}

_DURATION_EXACT = {
    "aaje thi": "since today", "aaj se": "since today", "today thi": "since today", "આજથી": "since today", "आज से": "since today",
    "gai kale thi": "since yesterday", "gaikale thi": "since yesterday", "kal se": "since yesterday", "kal se hai": "since yesterday", "ગઈકાલથી": "since yesterday", "ગઇકાલથી": "since yesterday", "कल से": "since yesterday",
    "be divas thi": "for two days", "be divas thi che": "for two days", "be divas thi taklif che": "for two days", "be divas thi problem che": "for two days", "be divas": "for two days", "2 divas thi": "for two days", "2 divas": "for two days",
    "lagbhag ek hafta": "for about one week", "lagbhag ek hafta se": "for about one week", "lagbhag ek mahino": "for about one month", "thoda divas thi": "for a few days", "ketlak divaso thi": "for several days", "બે દિવસથી": "for two days", "બે દિવસ": "for two days", "૨ દિવસથી": "for two days", "दो दिन से": "for two days", "दो दिन": "for two days", "2 दिन से": "for two days",
    "tran divas thi": "for three days", "tran divas": "for three days", "tran divas thi che": "for three days", "ત્રણ દિવસથી": "for three days", "ત્રણ દિવસથી છે": "for three days", "तीन दिन से": "for three days", "तीन दिन": "for three days",
    "ek athvadiya thi": "for one week", "ek hafta se": "for one week", "એક અઠવાડિયાથી": "for one week", "एक हफ्ते से": "for one week",
    "ek mahina thi": "for one month", "ek mahine se": "for one month", "એક મહિનાથી": "for one month", "एक महीने से": "for one month",
    "thoda time se": "for some time", "thode time se": "for some time", "kuch samay se": "for some time", "kuchh samay se": "for some time",
    "do hafte se": "for two weeks", "do hafton se": "for two weeks", "2 hafte se": "for two weeks", "2 hafton se": "for two weeks",
    "दो हफ्ते से": "for two weeks", "दो हफ़्ते से": "for two weeks", "दो सप्ताह से": "for two weeks", "पिछले दो हफ्तों से": "for two weeks",
    "છેલ્લા બે દિવસથી": "for two days", "છેલ્લાં બે દિવસથી": "for two days", "પાછલા બે દિવસથી": "for two days",
    "છેલ્લા ત્રણ દિવસથી": "for three days", "છેલ્લાં ત્રણ દિવસથી": "for three days", "પાછલા ત્રણ દિવસથી": "for three days",
    "છેલ્લા ચાર દિવસથી": "for four days", "છેલ્લાં ચાર દિવસથી": "for four days",
    "છેલ્લા પાંચ દિવસથી": "for five days", "છેલ્લાં પાંચ દિવસથી": "for five days",
    "पिछले तीन दिनों से": "for three days", "पिछले तीन दिन से": "for three days", "पिछले चार दिनों से": "for four days",
    "पिछले पांच दिनों से": "for five days", "पिछले पाँच दिनों से": "for five days", "कई दिनों से": "for several days",
    "lagbhag ek hafta se": "for about one week", "lagbhag ek hafte se": "for about one week",
    "लगभग एक हफ्ते से": "for about one week", "लगभग एक महीने से": "for about one month",
    "haal j sharu thayu": "it just started", "hamna j sharu thayu": "it just started", "હમણાં જ શરૂ થયું": "it just started", "अभी शुरू हुआ": "it just started",
}

_YES_NO_FIELDS = {"first_visit", "specific_doctor", "time_flexible", "confirm", "time_period"}

# Translate only question stems; this is used to identify a patient asking a side question.
_LOCAL_QUESTION_PATTERNS = [
    r"\b(?:shu|su|shun|kyare|kya|kem|kemna|ketla|ketli|ketlu|ketle|kyam|kyaare)\b",
    r"\b(?:kya|kab|kahan|kahaan|kaise|kyun|kyon|kitna|kitni|kitne|kaunsa|kaunsi|kaun)\b",
    r"(?:શું|શુ|ક્યારે|ક્યાં|કેમ|કેટલા|કેટલી|કેટલું|કેટલે|ક્યાંથી|શા માટે)",
    r"(?:क्या|कब|कहाँ|कहां|कैसे|क्यों|कितना|कितनी|कितने|कौन|कौनसा|कौनसी)",
    r"\b(?:hospital|clinic|opd|doctor|fees|fee|timing|time|address)\b.{0,45}\b(?:shu|su|ketla|kyare|kya|chhe|che|hai|hota|khulta)\b",
    r"(?:હોસ્પિટલ|ક્લિનિક|ઓપીડી|ડૉક્ટર).{0,35}(?:સમય|ફી|ક્યાં|ક્યારે|શું|ખુલે)",
    r"(?:अस्पताल|क्लिनिक|ओपीडी|डॉक्टर).{0,35}(?:समय|फीस|कहाँ|कब|क्या|खुलता)",
]


def normalize_multilingual_utterance(text: str) -> str:
    """Translate common whole-utterance/prefix patterns into English for local NLU."""
    raw = clean_text(text)
    if not raw:
        return raw
    key = _key(raw)
    if key in _EXACT_SYMPTOMS:
        return _EXACT_SYMPTOMS[key]
    if key in _DURATION_EXACT:
        return _DURATION_EXACT[key]

    # Local-language labels for multi-slot NLU; preserve the patient's actual name.
    value = raw
    patterns = [
        (r"^(?:mera|meri|mere)\s+(?:pura\s+)?naam\s+(.+?)\s+(?:hai|he|hain)$", r"My name is \1"),
        (r"^(?:maru|marun|maru\s+puru)\s+naam\s+(.+?)\s+(?:che|chhe|6)$", r"My name is \1"),
        (r"^(?:मेरा\s+)?(?:पूरा\s+)?नाम\s+(.+?)\s+है$", r"My name is \1"),
        (r"^(?:મારું\s+)?(?:પૂરું\s+)?નામ\s+(.+?)\s+છે$", r"My name is \1"),
        (r"^(?:મારુ\s+)?નામ\s+(.+?)\s+છે$", r"My name is \1"),
        (r"^(?:mera|meri)\s+(?:mobile|phone|contact)\s+(?:number\s+)?(?:is\s+)?(.+)$", r"My mobile number is \1"),
        (r"^(?:maro|maru)\s+(?:mobile|phone|contact)?\s*(?:number|number\s+chhe|number\s+che)?\s*(?:is|chhe|che|6)?\s*([\d\s]+)$", r"My mobile number is \1"),
        (r"^मेरा\s+मोबाइल\s+(?:नंबर|नम्बर)\s+(?:है\s+)?(.+)$", r"My mobile number is \1"),
        (r"^મારો\s+મોબાઇલ\s+નંબર\s+(.+)$", r"My mobile number is \1"),
        (r"^મારો\s+નંબર\s+(.+)$", r"My mobile number is \1"),
    ]
    for pattern, replacement in patterns:
        candidate = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
        if candidate != value:
            return clean_text(candidate)

    # Local-language doctor preferences become explicit NLP phrases while preserving the name.
    doctor_patterns = [
        (r"^મને\s+(?:ડૉક્ટર|ડોક્ટર)\s+(.+?)\s+(?:જોઈએ|જોઇએ|જોયે)$", r"I want to see Dr \1"),
        (r"^મારે\s+(?:ડૉક્ટર|ડોક્ટર)\s+(.+?)\s+(?:જોઈએ|જોઇએ|જોયે)$", r"I want to see Dr \1"),
        (r"^मुझे\s+डॉक्टर\s+(.+?)\s+चाहिए$", r"I want to see Dr \1"),
        (r"^मुझे\s+डॉ\.?\s*(.+?)\s+चाहिए$", r"I want to see Dr \1"),
        (r"^mane\s+(?:doctor|doktar)\s+(.+?)\s+(?:joiye|joie|joye)$", r"I want to see Dr \1"),
    ]
    for pattern, replacement in doctor_patterns:
        candidate = re.sub(pattern, replacement, value, flags=re.IGNORECASE)
        if candidate != value:
            return clean_text(candidate)

    # Translate clear local date/weekday tokens within otherwise free-form booking statements.
    # The ambiguous word "kal/કાલે/कल" is intentionally not translated to avoid guessing
    # between yesterday and tomorrow.
    date_replacements = [
        (r"आने\s+वाले\s+दिन", "tomorrow"), (r"कल\s+को", "tomorrow"),
        (r"आवती\s+काल(?:े)?", "tomorrow"), (r"आवતીકાલે", "tomorrow"),
        (r"आવतीકાલે", "tomorrow"), (r"આવતી\s*કાલે", "tomorrow"), (r"આવતીકાલે", "tomorrow"),
        (r"ગઈકાલે|ગઇકાલે|ગઈ\s+કાલે", "yesterday"), (r"कल\s+बीता", "yesterday"),
        (r"આજે|आज", "today"),
        (r"પરમદિવસે|પરમદિવસ", "day after tomorrow"),
        (r"अगले\s+सोमवार(?:\s+को)?", "next Monday"), (r"अगले\s+मंगलवार(?:\s+को)?", "next Tuesday"),
        (r"अगले\s+बुधवार(?:\s+को)?", "next Wednesday"), (r"अगले\s+गुरुवार(?:\s+को)?", "next Thursday"),
        (r"अगले\s+शुक्रवार(?:\s+को)?", "next Friday"), (r"अगले\s+शनिवार(?:\s+को)?", "next Saturday"),
        (r"अगले\s+रविवार(?:\s+को)?", "next Sunday"),
        (r"આવતા\s+સોમવારે|આગામી\s+સોમવારે", "next Monday"),
        (r"આવતા\s+મંગળવારે|આગામી\s+મંગળવારે", "next Tuesday"),
        (r"આવતા\s+બુધવારે|આગામી\s+બુધવારે", "next Wednesday"),
        (r"આવતા\s+ગુરુવારે|આગામી\s+ગુરુવારે", "next Thursday"),
        (r"આવતા\s+શુક્રવારે|આગામી\s+શુક્રવારે", "next Friday"),
        (r"આવતા\s+શનિવારે|આગામી\s+શનિવારે", "next Saturday"),
        (r"આવતા\s+રવિવારે|આગામી\s+રવિવારે", "next Sunday"),
        (r"सोमवार(?:\s+को)?|सोमवारे", "Monday"), (r"मंगलवार(?:\s+को)?", "Tuesday"),
        (r"बुधवार(?:\s+को)?", "Wednesday"), (r"गुरुवार(?:\s+को)?|बृहस्पतिवार", "Thursday"),
        (r"शुक्रवार(?:\s+को)?", "Friday"), (r"शनिवार(?:\s+को)?", "Saturday"), (r"रविवार(?:\s+को)?", "Sunday"),
        (r"સોમવારે|સોમવાર", "Monday"), (r"મંગળવારે|મંગળવાર", "Tuesday"),
        (r"બુધવારે|બુધવાર", "Wednesday"), (r"ગુરુવારે|ગુરુવાર", "Thursday"),
        (r"શુક્રવારે|શુક્રવાર", "Friday"), (r"શનિવારે|શનિવાર", "Saturday"),
        (r"રવિવારે|રવિવાર", "Sunday"),
        (r"somvare|somvaar|somvar", "Monday"), (r"mangalvare|mangalvaar|mangalvar", "Tuesday"),
        (r"budhvare|budhvaar|budhvar", "Wednesday"), (r"guruvare|guruvaar|guruwar|guruvar", "Thursday"),
        (r"shukravare|shukravaar|shukravar", "Friday"), (r"shanivare|shanivaar|shanivar", "Saturday"),
        (r"ravivare|ravivaar|ravivar", "Sunday"),
    ]
    for pattern, replacement in date_replacements:
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)

    # Translate common local time-of-day labels. Hour words are converted in the
    # field-specific normalizer below, where the current field is known to be time.
    for pattern, replacement in [
        (r"સવારે|સવારમાં|सुबह|प्रातः|saware|savare", "in the morning"),
        (r"બપોરે|બપોરમાં|दोपहर|bapore|dopahar", "in the afternoon"),
        (r"સાંજે|સાંજમાં|शाम|sanje|shaam", "in the evening"),
        (r"રાત્રે|રાતે|रात|रात्रि|raat", "at night"),
    ]:
        value = re.sub(pattern, replacement, value, flags=re.IGNORECASE)

    # Replace common symptom terms in a short answer, retaining duration clauses where possible.
    symptom_replacements = [
        (r"(?:તાવ|મને તાવ|बुखार|bukhar|bukhaar|taav|tav)", "fever"),
        (r"(?:માથાનો દુખાવો|માથું દુખે|सिर दर्द|सर दर्द|sir dard|sar dard)", "headache"),
        (r"(?:પેટમાં દુખાવો|પેટમાં દુખે|पेट दर्द|पेट में दर्द|pet dard|pait dard)", "stomach pain"),
        (r"(?:ઉધરસ|ખાંસી|ખાંસી|खांसी|खाँसी|khansi|khaansi|udharas)", "cough"),
        (r"(?:ગેસ|ગેસ થાય|gastric|gas problem|मुझे गैस|पेट में गैस)", "gas and stomach discomfort"),
        (r"(?:શરદી|सर्दी|जुकाम|sardi|shardi)", "cold"),
        (r"(?:ચક્કર|चक्कर|chakkar)", "dizziness"),
        (r"(?:કમજોરી|નબળાઈ|कमजोरी|kamjori|kamzori)", "weakness"),
        (r"(?:ઉલટી|उल्टी|ulti)", "vomiting"),
        (r"(?:છાતીમાં દુખાવો|સીने में दर्द|सीने में दर्द|chhati ma dukhavo|chhati ma dukhay)", "chest pain"),
    ]
    found: list[str] = []
    lowered = raw.casefold()
    # Global conversion only when the utterance looks like a health answer, not a question or a name.
    if not any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in _LOCAL_QUESTION_PATTERNS):
        for pattern, label in symptom_replacements:
            if re.search(pattern, lowered, flags=re.IGNORECASE) and label not in found:
                found.append(label)
        if found and (re.search(r"(?:mujhe|mane|mne|મને|मुझे|હું|મેં|मुझे|i have|i feel|problem|દુખે|છે|છे|है|हो रहा)", lowered, re.I) or len(key.split()) <= 4):
            if len(found) == 1:
                label = found[0]
                article = "an" if label[0] in "aeiou" else "a"
                if label in {"fever", "headache", "stomach pain", "cold", "dizziness", "weakness", "vomiting", "chest pain", "cough"}:
                    return f"I have {article} {label}" if label not in {"stomach pain", "chest pain", "headache", "fever", "cold", "weakness", "vomiting", "dizziness"} else f"I have {label}"
            return "I have " + ", and ".join(found)
    return value


def detect_time_period(text: str, hour: int | str | None = None) -> str | None:
    """Detect an explicitly spoken AM/PM or day-period in English, Gujarati or Hindi.

    This also handles speech-to-text spellings of the letter names, such as
    "A M", "એ એમ", "એએમ", "ए एम" and "पीएम". A bare "night" is interpreted
    relative to the supplied hour (1-5 and 12 mean AM; later hours mean PM).
    """
    key = _key(text)
    if not key:
        return None
    tokens = key.split()

    def has_sequence(sequence: tuple[str, ...]) -> bool:
        width = len(sequence)
        return any(tuple(tokens[i:i + width]) == sequence for i in range(len(tokens) - width + 1))

    # Spoken letter-name variants after punctuation and whitespace normalization.
    am_letter = any(has_sequence(seq) for seq in (
        ("am",), ("a", "m"), ("એએમ",), ("એ", "એમ"), ("एएम",), ("ए", "एम"),
    ))
    pm_letter = any(has_sequence(seq) for seq in (
        ("pm",), ("p", "m"), ("પીએમ",), ("પી", "એમ"), ("पीएम",), ("पी", "एम"),
    ))

    # Avoid reading ordinary English "I am ..." as the AM time marker.
    if am_letter and "am" in tokens and not any(token.isdigit() for token in tokens):
        if tokens[0] in {"i", "im", "i'm", "you", "we", "they", "he", "she", "it"} and len(tokens) > 1:
            am_letter = False

    am_daypart = any(marker in key for marker in (
        "morning", "before noon", "in the morning", "savare", "saware",
        "સવારે", "સવારમાં", "સવારના", "सुबह", "प्रातः", "प्रात",
    ))
    pm_daypart = any(marker in key for marker in (
        "afternoon", "after noon", "evening", "tonight", "in the evening",
        "bapore", "dopahar", "sanje", "shaam", "બપોરે", "બપોરમાં",
        "સાંજે", "સાંજમાં", "दोपहर", "शाम",
    ))
    night_daypart = any(marker in key for marker in (
        "at night", "night", "raat", "રાત્રે", "રાતે", "रात", "रात्रि",
    ))

    has_am = am_letter or am_daypart
    has_pm = pm_letter or pm_daypart
    if has_am and has_pm:
        return None
    if has_am:
        return "AM"
    if has_pm:
        return "PM"
    if night_daypart:
        try:
            numeric_hour = int(str(hour).split(":", 1)[0]) if hour is not None else None
        except (TypeError, ValueError):
            numeric_hour = None
        if numeric_hour is None:
            return None
        return "AM" if numeric_hour == 12 or 1 <= numeric_hour <= 5 else "PM"
    return None


def _has_explicit_meridiem(text: str) -> bool:
    key = _key(text)
    tokens = key.split()
    for sequence in (("am",), ("a", "m"), ("pm",), ("p", "m"),
                     ("એએમ",), ("એ", "એમ"), ("પીએમ",), ("પી", "એમ"),
                     ("एएम",), ("ए", "एम"), ("पीएम",), ("पी", "एम")):
        width = len(sequence)
        if any(tuple(tokens[i:i + width]) == sequence for i in range(len(tokens) - width + 1)):
            return True
    return False


def _normalize_local_time(text: str) -> str | None:
    """Convert common Gujarati/Hindi/Romanized time phrases into English time text.

    Only used when the active field is appointment time. If the patient does not
    state morning/afternoon/evening, return an hour/minute phrase without AM/PM so
    the backend can ask a clarification rather than guessing.
    """
    raw = clean_text(text)
    key = _key(raw)
    if not key:
        return None

    # Normalize spoken/typed local digits to ASCII first.
    ascii_text = "".join(str(unicodedata.digit(ch)) if ch.isdecimal() else ch for ch in raw)
    low = ascii_text.casefold()

    # Let the main English parser handle ordinary numeric clock formats so a
    # minute component such as "3:30 PM" is never collapsed to "3 PM" here.
    if re.fullmatch(r"(?:at\s+|around\s+|about\s+)?\d{1,2}:\d{2}\s*(?:a\.?m\.?|p\.?m\.?)", low):
        return None

    # Familiar exact phrases; broader number-word logic follows below.
    exact = {
        "savare das vagye": "10 AM", "saware das vagye": "10 AM", "savare das vage": "10 AM",
        "savare nav vagye": "9 AM", "saware nav vagye": "9 AM", "savare 10 vagye": "10 AM",
        "bapore tran vagye": "3 PM", "bapore tran vage": "3 PM", "sanje saat vagye": "7 PM",
        "sanje saat vage": "7 PM", "raat na das vagye": "10 PM", "raatre das vagye": "10 PM",
        "સવારે દસ વાગ્યે": "10 AM", "સવારે 10 વાગ્યે": "10 AM", "સવારે ૧૦ વાગ્યે": "10 AM",
        "સવારે નવ વાગ્યે": "9 AM", "બપોરે ત્રણ વાગ્યે": "3 PM", "બપોરે 3 વાગ્યે": "3 PM",
        "સાંજે સાત વાગ્યે": "7 PM", "રાત્રે દસ વાગ્યે": "10 PM", "રાત્રે 10 વાગ્યે": "10 PM",
        "सुबह दस बजे": "10 AM", "सुबह 10 बजे": "10 AM", "सुबह नौ बजे": "9 AM",
        "दोपहर तीन बजे": "3 PM", "दोपहर 3 बजे": "3 PM", "शाम सात बजे": "7 PM", "शाम 7 बजे": "7 PM",
        "रात दस बजे": "10 PM", "रात 10 बजे": "10 PM", "दोपहर बारह बजे": "12 PM",
    }
    if key in exact:
        return exact[key]

    # Common number words in Hindi, Gujarati and Romanized speech.
    number_words = {
        "એક": 1, "एक": 1, "ek": 1, "एकदम": 1, "એકા": 1,
        "બે": 2, "दो": 2, "do": 2, "be": 2, "બ": 2,
        "ત્રણ": 3, "तीन": 3, "teen": 3, "tran": 3,
        "ચાર": 4, "चार": 4, "char": 4, "chaar": 4,
        "પાંચ": 5, "पांच": 5, "पाँच": 5, "panch": 5, "paanch": 5,
        "છ": 6, "છ વાગે": 6, "छह": 6, "छः": 6, "chha": 6, "chhah": 6,
        "સાત": 7, "सात": 7, "saat": 7, "sat": 7,
        "આઠ": 8, "आठ": 8, "aath": 8,
        "નવ": 9, "नौ": 9, "nau": 9, "nav": 9,
        "દસ": 10, "दस": 10, "das": 10,
        "અગિયાર": 11, "ग्यारह": 11, "agiyar": 11, "gyarah": 11,
        "બાર": 12, "बारह": 12, "barah": 12, "baarah": 12,
    }

    # Determine explicit time-of-day. A bare hour remains ambiguous.
    detected_period = detect_time_period(raw)
    period = detected_period
    if period is None and re.search(r"(?:રાત્રે|રાતે|रात|रात्रि|\braat\b|\btonight\b|\bat night\b|\bnight\b)", low, re.I):
        period = "NIGHT"

    # A time marker, a spoken local number, an explicit AM/PM, or an English
    # clock expression ("tomorrow at 10") makes a number a time candidate.
    has_local_clock_marker = bool(re.search(r"(?:વાગે|વાગ્યે|બજે|बजे|वाजे|\bvagye\b|\bvage\b|\bbaje\b|સાડા|સાડે|સવા|પોણા|साढ़े|साढे|सवा|पौने|\bsaadhe\b|\bsade\b|\bsava\b|\bpaune\b|\bpouna\b|\b(?:at|around|about)\s+\d{1,2}\b)", low, re.I))
    has_local_digit_word = any(token in number_words for token in key.split())
    has_period_marker = _has_explicit_meridiem(raw) or detected_period is not None or period == "NIGHT"
    if not has_local_clock_marker and not has_local_digit_word and not has_period_marker:
        return None

    # Fractional-hour prefixes: saade teen=3:30; sava teen=3:15; paune char=3:45.
    minute = 0
    numeric_clock = re.search(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", low)
    if numeric_clock:
        minute = int(numeric_clock.group(2))
    time_tokens = set(key.split())
    quarter_to = bool(time_tokens & {"પોણા", "પૌને", "पौने", "paune", "pouna", "pone"})
    half_past = bool(time_tokens & {"સાડા", "સાડે", "साढ़े", "साढे", "saadhe", "sade"})
    quarter_past = bool(time_tokens & {"સવા", "सवा", "sava", "savaa"})
    if quarter_to:
        minute = 45
    elif half_past:
        minute = 30
    elif quarter_past:
        minute = 15

    # Numeric clock phrase like "સવારે ૧૦ વાગ્યે". Prefer the number adjacent
    # to a local clock marker or the number following English "at" so a date or
    # phone number earlier in the same sentence is not mistaken for the hour.
    hour = None
    numeric_match = re.search(r"(?<!\d)(\d{1,2})(?!\d)(?=\s*(?:વાગે|વાગ્યે|બજે|बजे|वाजे|\bvagye\b|\bvage\b|\bbaje\b))", low, re.I)
    if not numeric_match:
        numeric_match = re.search(r"\b(?:at|around|about)\s+(\d{1,2})(?!\d)", low, re.I)
    if not numeric_match:
        numeric_match = re.search(r"(?<!\d)(\d{1,2})(?!\d)", low)
    if numeric_match:
        hour = int(numeric_match.group(1))

    if hour is None:
        tokens = key.split()
        # Prefer the first hour number after fractional markers, ignoring time-of-day labels.
        for token in tokens:
            token = token.strip(".,!?;:")
            if token in number_words:
                hour = number_words[token]
                break
            # Hindi/English numeric word compounds with a phrase may be recognized directly.
            if token.isdigit() and 1 <= int(token) <= 24:
                hour = int(token)
                break
    if hour is None or not 1 <= hour <= 24:
        return None

    if quarter_to:
        hour -= 1
        if hour == 0:
            hour = 12
    if hour > 12:
        if hour <= 23:
            period = "PM" if hour >= 12 else "AM"
            hour = hour % 12 or 12
        else:
            return None

    if period == "NIGHT":
        # At night, 12 means midnight; the early-morning hours remain AM.
        period = "AM" if hour == 12 or 1 <= hour <= 5 else "PM"

    if period in {"AM", "PM"}:
        return f"{hour}:{minute:02d} {period}" if minute else f"{hour} {period}"
    if minute:
        minute_words = {15: "fifteen", 30: "thirty", 45: "forty-five"}[minute]
        return f"{hour} {minute_words}"
    return str(hour)


def normalize_answer_for_step(text: str, step: str) -> str:
    """Normalize one answer based on the active appointment field.

    Unknown/ambiguous text is returned unchanged; validation should then request
    clarification instead of guessing or silently filling a slot.
    """
    raw = clean_text(text)
    if not raw:
        return raw
    key = _key(raw)

    if step == "first_visit":
        # Context-specific normalization is safer than making phrases like "first time"
        # mean NO for every yes/no question in the whole conversation.
        no_visit_patterns = [
            r"^(?:this is )?(?:my )?first (?:time|visit)(?: here| at this hospital)?$",
            r"^(?:i am )?visiting (?:for )?the first time$",
            r"^(?:i have )?never (?:visited|been to) (?:this )?(?:hospital|clinic|here)(?: before)?$",
            r"^(?:i have not|i haven't|i did not|i didn't) (?:visited|been to) (?:this )?(?:hospital|clinic|here)(?: before)?$",
            r"^(?:i have not visited before|i haven't visited before|not yet|never been here)$",
            r"^(?:આ પહેલી મુલાકાત છે|હું પહેલી વાર આવ્યો છું|હું પહેલી વાર આવી છું|પહેલી વાર|હું પહેલાં આવ્યો નથી|હું પહેલા આવ્યો નથી)$",
            r"^(?:मैं पहली बार आया हूँ|मैं पहली बार आई हूँ|पहली बार|मैं पहले नहीं आया|मैं पहले नहीं आई|अभी तक नहीं)$",
        ]
        if any(re.fullmatch(pattern, key, flags=re.IGNORECASE) for pattern in no_visit_patterns):
            return "No"
        yes_visit_patterns = [
            r"^(?:i have|i've|i already) (?:visited|been to) (?:this )?(?:hospital|clinic)(?: before)?$",
            r"^(?:i have been here before|i've been here before|i visited this hospital before|i came here before)$",
            r"^(?:હું પહેલાં આવ્યો છું|હું પહેલા આવ્યો છું|હું અગાઉ આવ્યો છું|હું પહેલાં આવી છું|હું આ હોસ્પિટલમાં પહેલાં આવ્યો છું)$",
            r"^(?:मैं पहले आ चुका हूँ|मैं पहले आई हूँ|मैं पहले आ चुका हूं|पहले आया हूँ|पहले से मरीज हूँ)$",
        ]
        if any(re.fullmatch(pattern, key, flags=re.IGNORECASE) for pattern in yes_visit_patterns):
            return "Yes"
        return raw
    if step == "specific_doctor":
        if key in {
            "any doctor", "any available doctor", "no preference", "whoever is available", "doesn't matter", "does not matter",
            "koi bhi doctor chalega", "koi bhi chalega", "koi pan doctor chale", "koi pan chale",
            "કોઈપણ ડૉક્ટર ચાલશે", "કોઈ પણ ડૉક્ટર ચાલશે", "કોઈપણ ડૉક્ટર", "કોઈપણ ચાલશે",
            "कोई भी डॉक्टर चलेगा", "कोई भी चलेगा", "कोई भी डॉक्टर", "कोई भी",
        }:
            return "No"
        if re.search(r"(?:i want(?: to see)?|i would like(?: to see)?|i'd like(?: to see)?|i prefer|please book me with|my preferred doctor is)\s+(?:dr\.?|doctor)\s+", raw, re.I):
            return "Yes"
        if re.fullmatch(r"\s*(?:dr\.?|doctor)\s+[^,;!?]{2,70}?(?:\s+please)?[.!]?\s*", raw, re.I):
            simple_doctor_name = re.sub(r"\s+(?:please|sir|saheb|ji)$", "", raw, flags=re.I).strip(" .,!?;:").strip("'\"")
            if simple_doctor_name.casefold() not in {"doctor available", "doctor please", "dr unknown"}:
                return "Yes"
        return raw
    if step in _YES_NO_FIELDS:
        return raw
    if step == "problem":
        return _EXACT_SYMPTOMS.get(key, normalize_multilingual_utterance(raw))
    if step == "symptom_duration":
        return _DURATION_EXACT.get(key, normalize_multilingual_utterance(raw))
    if step == "name":
        value = raw
        # Remove the common name-introduction phrase without altering the actual name.
        patterns = [
            r"^(?:my full name is|my name is|name is|i am|i'm|this is|you can call me)\s+",
            r"^(?:mera|meri|mere)\s+(?:pura\s+)?naam\s+",
            r"^(?:maru|marun)\s+naam\s+",
            r"^(?:मेरा\s+)?(?:पूरा\s+)?नाम\s+",
            r"^(?:મારું\s+)?(?:પૂરું\s+)?નામ\s+",
            r"^(?:મારુ\s+)?નામ\s+",
        ]
        for pattern in patterns:
            value = re.sub(pattern, "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s+(?:hai|he|hain|che|chhe|છે|है)$", "", value, flags=re.IGNORECASE).strip(" ,.!?'")
        return value or raw
    if step == "date":
        date_map = {
            "aaj": "today", "aaje": "today", "આજે": "today", "आज": "today",
            "aavti kale": "tomorrow", "aavtikale": "tomorrow", "aavti kaale": "tomorrow", "આવતીકાલે": "tomorrow", "આવતી કાલે": "tomorrow", "कल को": "tomorrow",
            "gai kale": "yesterday", "gaikale": "yesterday", "ગઈકાલે": "yesterday", "ગઇકાલે": "yesterday", "कल बीता": "yesterday",
            "પરમદિવસે": "day after tomorrow", "પરમદિવસ": "day after tomorrow",
            "aaje": "today", "aaj": "today", "આજ": "today", "आज ही": "today",
        }
        if key in date_map:
            return date_map[key]
        weekday_map = {
            "ravivar": "Sunday", "ravivare": "Sunday", "રવિવારે": "Sunday", "रविवार": "Sunday",
            "somvar": "Monday", "somvare": "Monday", "somvaar": "Monday", "સોમવારે": "Monday", "सोमवार": "Monday",
            "mangalvar": "Tuesday", "mangalvare": "Tuesday", "મંગળવારે": "Tuesday", "मंगलवार": "Tuesday",
            "budhvar": "Wednesday", "budhvare": "Wednesday", "બુધવારે": "Wednesday", "बुधवार": "Wednesday",
            "guruwar": "Thursday", "guruvaar": "Thursday", "guruvar": "Thursday", "ગુરુવારે": "Thursday", "गुरुवार": "Thursday",
            "shukravar": "Friday", "shukravare": "Friday", "શુક્રવારે": "Friday", "शुक्रवार": "Friday",
            "shanivar": "Saturday", "shanivare": "Saturday", "શનિવારે": "Saturday", "શનિવારે": "Saturday", "शनिवार": "Saturday",
            "પછીના સોમવારે": "next Monday", "આવતા સોમવારે": "next Monday", "આગામી સોમવારે": "next Monday",
            "પછીના મંગળવારે": "next Tuesday", "આવતા મંગળવારે": "next Tuesday", "આગામી મંગળવારે": "next Tuesday",
            "પછીના બુધવારે": "next Wednesday", "આવતા બુધવારે": "next Wednesday", "આગામી બુધવારે": "next Wednesday",
            "પછીના ગુરુવારે": "next Thursday", "આવતા ગુરુવારે": "next Thursday", "આગામી ગુરુવારે": "next Thursday",
            "પછીના શુક્રવારે": "next Friday", "આવતા શુક્રવારે": "next Friday", "આગામી શુક્રવારે": "next Friday",
            "પછીના શનિવારે": "next Saturday", "આવતા શનિવારે": "next Saturday", "આગામી શનિવારે": "next Saturday",
            "પછીના રવિવારે": "next Sunday", "આવતા રવિવારે": "next Sunday", "આગામી રવિવારે": "next Sunday",
            "अगले सोमवार": "next Monday", "अगले मंगलवार": "next Tuesday", "अगले बुधवार": "next Wednesday",
            "अगले गुरुवार": "next Thursday", "अगले शुक्रवार": "next Friday", "अगले शनिवार": "next Saturday", "अगले रविवार": "next Sunday",
        }
        if key in weekday_map:
            return weekday_map[key]
        local_day_numbers = {
            # Gujarati
            "એક": "1", "બે": "2", "ત્રણ": "3", "ચાર": "4", "પાંચ": "5", "છ": "6", "સાત": "7", "આઠ": "8", "નવ": "9", "દસ": "10",
            "અગિયાર": "11", "બાર": "12", "તેર": "13", "ચૌદ": "14", "પંદર": "15", "સોળ": "16", "સત્તર": "17", "અઢાર": "18", "ઓગણીસ": "19", "વીસ": "20", "એકવીસ": "21", "બાવીસ": "22", "તેવીસ": "23", "ચોવીસ": "24", "પચ્ચીસ": "25", "પચીસ": "25", "છવ્વીસ": "26", "સત્તાવીસ": "27", "અઠ્ઠાવીસ": "28", "ઓગણત્રીસ": "29", "ત્રીસ": "30", "એકત્રીસ": "31",
            # Hindi
            "एक": "1", "दो": "2", "तीन": "3", "चार": "4", "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6", "सात": "7", "आठ": "8", "नौ": "9", "दस": "10", "ग्यारह": "11", "बारह": "12", "तेरह": "13", "चौदह": "14", "पंद्रह": "15", "पन्द्रह": "15", "सोलह": "16", "सत्रह": "17", "अठारह": "18", "उन्नीस": "19", "बीस": "20", "इक्कीस": "21", "बाईस": "22", "तेईस": "23", "चौबीस": "24", "पच्चीस": "25", "छब्बीस": "26", "सत्ताईस": "27", "अट्ठाईस": "28", "उनतीस": "29", "तीस": "30", "इकतीस": "31",
            # Romanized variants
            "vees": "20", "vis": "20", "pachis": "25", "pachchis": "25", "pachish": "25", "sattais": "27", "sattaavis": "27", "atis": "28", "athavis": "28", "ikattis": "31",
        }
        if key in local_day_numbers:
            return local_day_numbers[key]
        # Spoken day with a native-language date suffix, e.g. "પચ્ચીસમી તારીખે" / "सत्ताईस तारीख".
        date_suffixes = ("તારીખે", "તારીખ", "તારીખે જ", "તારીખના", "तारीख को", "तारीख", "તારીખે", "tarikhe", "tarikh")
        for suffix in date_suffixes:
            if key.endswith(" " + suffix):
                prefix = key[:-(len(suffix)+1)].strip()
                prefix = re.sub(r"(?:મી|મીએ|મા|મું)$", "", prefix)
                prefix = re.sub(r"(?:वीं|वां|वें|वी|वीं)$", "", prefix)
                # Convert localized numeric glyphs to ASCII before validation.
                numeric = "".join(str(unicodedata.digit(ch)) if ch.isdecimal() else ch for ch in prefix)
                if numeric.isdigit() and 1 <= int(numeric) <= 31:
                    return str(int(numeric))
                if prefix in local_day_numbers:
                    return local_day_numbers[prefix]
        # Numeric ordinal with local suffix (e.g. 25મી / २५वीं).
        m = re.fullmatch(r"(\d{1,2})(?:મી|મીએ|वीं)?(?: તારીખે?| तारीख)?", key)
        if m:
            numeric = "".join(str(unicodedata.digit(ch)) if ch.isdecimal() else ch for ch in m.group(1))
            if numeric.isdigit() and 1 <= int(numeric) <= 31:
                return str(int(numeric))
        return raw
    if step == "time":
        value = normalize_multilingual_utterance(raw)
        local_time = _normalize_local_time(raw)
        if local_time is not None:
            return local_time
        time_map = {
            "savare das vagye": "10 AM", "saware das vagye": "10 AM", "savare 10 vagye": "10 AM", "સવારે દસ વાગ્યે": "10 AM", "સવારે ૧૦ વાગ્યે": "10 AM", "सुबह दस बजे": "10 AM", "सुबह 10 बजे": "10 AM",
            "savare nav vagye": "9 AM", "સવારે નવ વાગ્યે": "9 AM", "सुबह नौ बजे": "9 AM",
            "bapore tran vagye": "3 PM", "બપોરે ત્રણ વાગ્યે": "3 PM", "दोपहर तीन बजे": "3 PM", "दोपहर 3 बजे": "3 PM",
            "sanje saat vagye": "7 PM", "સાંજે સાત વાગ્યે": "7 PM", "शाम सात बजे": "7 PM", "शाम 7 बजे": "7 PM",
            "raat na das vagye": "10 PM", "રાત્રે દસ વાગ્યે": "10 PM", "रात दस बजे": "10 PM", "रात 10 बजे": "10 PM",
            "bapore bar vagye": "12 PM", "બપોરે બાર વાગ્યે": "12 PM", "दोपहर बारह बजे": "12 PM",
        }
        return time_map.get(key, value)
    return normalize_multilingual_utterance(raw)


def looks_like_local_question(text: str) -> bool:
    value = clean_text(text)
    return any(re.search(pattern, value, re.IGNORECASE) for pattern in _LOCAL_QUESTION_PATTERNS)
