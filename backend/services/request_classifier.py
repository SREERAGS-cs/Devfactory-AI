from dataclasses import dataclass
import json
import re

from backend.services.llm_service import generate_response

VALID_INTENTS = frozenset({
    "GREETING",
    "GENERAL_QUERY",
    "DEVELOPMENT_REQUEST",
    "CLARIFICATION_REQUIRED",
    "IRRELEVANT",
})

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|hii+|good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|"
    r"what(?:'s|\s+is)\s+up|yo|greetings|thanks|thank\s+you|bye|goodbye)"
    r"[!.,?\s]*$",
    re.IGNORECASE,
)

_GENERAL_QUERY_RE = re.compile(
    r"^\s*(?:"
    r"what\s+can\s+you\s+(?:do|build|create|make|help\s+with)|"
    r"what\s+(?:is|does)\s+devfactory(?:\s+ai)?(?:\s+do)?|"
    r"how\s+does\s+devfactory(?:\s+ai)?\s+work|"
    r"who\s+are\s+you|what\s+are\s+(?:your\s+capabilities|the\s+(?:6|six)\s+agents)|"
    r"explain\s+(?:devfactory(?:\s+ai)?|your\s+workflow|the\s+agents)|"
    r"help"
    r")[?!.,\s]*$",
    re.IGNORECASE,
)

_VAGUE_REQUEST_RE = re.compile(
    r"^\s*(?:"
    r"(?:can\s+you\s+)?help\s+me(?:\s+with\s+(?:my|a)\s+project)?|"
    r"i\s+need\s+(?:an?\s+app|a\s+project|a\s+system|help)|"
    r"(?:build|create|make)\s+(?:something|an?\s+app|a\s+project)|"
    r"fix\s+it|debug\s+it"
    r")[!.,?\s]*$",
    re.IGNORECASE,
)

_INFO_QUESTION_RE = re.compile(
    r"^\s*(?:how\s+(?:do|does|can)\s+(?:you|devfactory)|what\s+(?:is|are|does|do)\s+|"
    r"why\s+(?:do|does)|can\s+you\s+explain|tell\s+me\s+(?:about|how))\b",
    re.IGNORECASE,
)

_DEV_ACTION_RE = re.compile(
    r"\b(?:build|create|implement|add|update|modify|fix|debug|refactor|test|"
    r"develop|generate|write|design|optimize|integrate|setup|deploy|"
    r"error|bug|exception|traceback|crash|failing|issue)\b",
    re.IGNORECASE,
)

_DEV_DOMAIN_RE = re.compile(
    r"\b(?:app|application|system|software|api|cli|web|website|code|script|"
    r"function|class|module|feature|tool|service|database|db|sql|sqlite|"
    r"login|auth|page|endpoint|backend|frontend|python|flask|fastapi|"
    r"django|streamlit|pytest|unittest|attendance|student|invoice|calculator|"
    r"todo|manager|tracker|dashboard|repo|repository|file)\b|\.[a-z]{1,4}\b",
    re.IGNORECASE,
)

_IRRELEVANT_RE = re.compile(
    r"\b(?:weather|forecast|temperature|joke|riddle|poem|song|recipe|"
    r"cook|cricket|football|soccer|movie|horoscope|stock\s+price)\b",
    re.IGNORECASE,
)

_DEFAULT_REPLIES = {
    "GREETING": (
        "Hello! I'm **DevFactory AI**, your 6-agent software engineering assistant. "
        "Describe a software project you'd like to build, extend, or debug, and I'll get started."
    ),
    "GENERAL_QUERY": (
        "**DevFactory AI** is an autonomous 6-agent SDLC platform (`Requirements`, `Design`, "
        "`Coding`, `Testing`, `Debugging`, and `Documentation`).\n\n"
        "I can build new Python/web/CLI applications from scratch, inspect existing workspaces, "
        "add features safely, run tests, and fix bugs. Tell me what you'd like to build or modify!"
    ),
    "CLARIFICATION_REQUIRED": (
        "I'd be happy to help! Could you share a bit more detail about what you want to build or fix "
        "(for example: key features, language/framework, or which file/bug you're working on)?"
    ),
    "IRRELEVANT": (
        "I'm **DevFactory AI**, a software engineering platform focused on designing, coding, "
        "testing, debugging, and documenting software projects. "
        "Please share a software development or debugging task if you'd like me to help!"
    ),
}

CLASSIFIER_SYSTEM_PROMPT = (
    "You are an intent classifier for DevFactory AI, an agentic software engineering platform.\n"
    "Classify the user's message into EXACTLY ONE of:\n"
    "- GREETING: Simple greetings or casual chitchat.\n"
    "- GENERAL_QUERY: Questions about DevFactory AI, its agents, or capabilities.\n"
    "- DEVELOPMENT_REQUEST: Any request to build, modify, fix, debug, test, or document software/code.\n"
    "- CLARIFICATION_REQUIRED: A vague software/help request lacking enough detail to start.\n"
    "- IRRELEVANT: Unrelated to software development or DevFactory AI.\n\n"
    "Respond ONLY with valid JSON: "
    '{"intent":"<CATEGORY>","response":"<short helpful reply if not DEVELOPMENT_REQUEST, else empty>","reason":"<brief>"}'
)


@dataclass(frozen=True)
class ClassificationResult:
    intent: str
    reply: str
    reason: str = ""
    used_llm: bool = False


def _deterministic_classify(text: str) -> ClassificationResult | None:
    if not text:
        return ClassificationResult(
            intent="CLARIFICATION_REQUIRED",
            reply=_DEFAULT_REPLIES["CLARIFICATION_REQUIRED"],
            reason="Empty message.",
        )

    # Check capability questions before dev actions (e.g., "What can you build?")
    if _GENERAL_QUERY_RE.match(text):
        return ClassificationResult(
            intent="GENERAL_QUERY",
            reply=_DEFAULT_REPLIES["GENERAL_QUERY"],
            reason="Capability/information question about DevFactory AI.",
        )

    # Check vague requests before general dev signals (e.g., "I need an app", "Help me with my project")
    if _VAGUE_REQUEST_RE.match(text):
        return ClassificationResult(
            intent="CLARIFICATION_REQUIRED",
            reply=_DEFAULT_REPLIES["CLARIFICATION_REQUIRED"],
            reason="Request is too vague to start the SDLC workflow.",
        )

    # Development signals take precedence over greetings (e.g., "Hi, I need help fixing my Python code"),
    # but informational questions (e.g., "How do you test Python code?") should go to the LLM classifier.
    if (
        _DEV_ACTION_RE.search(text)
        and _DEV_DOMAIN_RE.search(text)
        and not _INFO_QUESTION_RE.match(text)
    ):
        return ClassificationResult(
            intent="DEVELOPMENT_REQUEST",
            reply="",
            reason="Contains software development action and domain target.",
        )

    if _GREETING_RE.match(text):
        return ClassificationResult(
            intent="GREETING",
            reply=_DEFAULT_REPLIES["GREETING"],
            reason="Simple greeting or casual conversation.",
        )

    if _IRRELEVANT_RE.search(text) and not _DEV_DOMAIN_RE.search(text):
        return ClassificationResult(
            intent="IRRELEVANT",
            reply=_DEFAULT_REPLIES["IRRELEVANT"],
            reason="Topic unrelated to software engineering.",
        )

    return None


def classify_user_request(message: str, use_llm: bool = True) -> ClassificationResult:
    """
    Classify an incoming user message before activating the SDLC workflow.
    Uses fast deterministic checks for obvious cases and a lightweight LLM call
    only for ambiguous messages.
    """
    text = (message or "").strip()
    det = _deterministic_classify(text)
    if det is not None:
        return det

    if not use_llm:
        if _INFO_QUESTION_RE.match(text):
            return ClassificationResult(
                intent="GENERAL_QUERY",
                reply=_DEFAULT_REPLIES["GENERAL_QUERY"],
                reason="Informational question (offline).",
            )
        if _DEV_ACTION_RE.search(text) or _DEV_DOMAIN_RE.search(text):
            return ClassificationResult(intent="DEVELOPMENT_REQUEST", reply="", reason="Offline dev heuristic.")
        return ClassificationResult(
            intent="CLARIFICATION_REQUIRED",
            reply=_DEFAULT_REPLIES["CLARIFICATION_REQUIRED"],
            reason="Ambiguous request (offline).",
        )

    try:
        raw = generate_response(
            CLASSIFIER_SYSTEM_PROMPT,
            json.dumps({"message": text}),
            timeout=15,
        )
        cleaned = (raw or "").strip()
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence:
            cleaned = fence.group(1)
        else:
            brace = re.search(r"(\{.*\})", cleaned, re.DOTALL)
            if brace:
                cleaned = brace.group(1)
        parsed = json.loads(cleaned)
        intent = str(parsed.get("intent") or "").strip().upper()
        if intent not in VALID_INTENTS:
            raise ValueError(f"Invalid intent: {intent}")
        reply = str(parsed.get("response") or "").strip()
        if intent != "DEVELOPMENT_REQUEST" and not reply:
            reply = _DEFAULT_REPLIES[intent]
        return ClassificationResult(
            intent=intent,
            reply=reply,
            reason=str(parsed.get("reason") or ""),
            used_llm=True,
        )
    except Exception:
        return ClassificationResult(
            intent="CLARIFICATION_REQUIRED",
            reply=_DEFAULT_REPLIES["CLARIFICATION_REQUIRED"],
            reason="Classifier error/timeout; requesting clarification instead of starting workflow.",
        )
