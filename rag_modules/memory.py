"""
MODULE 2: 4-LAYER SURGICAL MEMORY
Chat history ke liye Vector DB use nahi karte. Sirf zaroori 4 layers memory me rakhte hain:
- Layer 1: session_meta   -> session ki basic info (CLI / mode)
- Layer 2: explicit_facts -> user ki saved preferences
- Layer 3: user_digests   -> last 15 user questions ka chhota summary
- Layer 4: recent_turns   -> last 4 Q/A turns (sliding window)
"""

import json
from dataclasses import dataclass, field


@dataclass
class SurgicalMemory:
    session_meta: dict = field(
        default_factory=lambda: {"channel": "CLI", "mode": "Advanced-RAG"}
    )
    explicit_facts: list = field(default_factory=list)
    user_digests: list = field(default_factory=list)
    recent_turns: list = field(default_factory=list)

    def record_turn(self, user_query, assistant_answer):
        """Har Q/A ke baad memory update karta hai (purane items trim karke)."""
        short_topic = user_query.strip()[:120]
        if short_topic:
            self.user_digests.append(short_topic)
            self.user_digests = self.user_digests[-15:]

        turn = {
            "q": user_query[:220],
            "a": assistant_answer[:220],
        }
        self.recent_turns.append(turn)
        self.recent_turns = self.recent_turns[-4:]

    def reset(self):
        """Nayi PDF ingest hone par purani chat memory clear karta hai."""
        self.user_digests.clear()
        self.recent_turns.clear()

    def recent_context_text(self):
        """Sirf last 2 turns deta hai taaki 'it', 'that', 'usme' jaise pronouns resolve ho sakein."""
        lines = []
        for turn in self.recent_turns[-2:]:
            lines.append(f"User: {turn['q']}\nAssistant: {turn['a']}")
        return "\n".join(lines)

    def format_for_prompt(self):
        """Memory ko readable text bana kar LLM prompt ke USER_MEMORY section me daalta hai."""
        if not self.explicit_facts and not self.user_digests and not self.recent_turns:
            return "None"

        prefs = "; ".join(self.explicit_facts)
        if not prefs:
            prefs = "None"

        topics = "; ".join(self.user_digests[-15:])
        recent_text = self.recent_context_text()
        if not recent_text:
            recent_text = "None"

        return (
            f"Session: {json.dumps(self.session_meta)}\n"
            f"Preferences: {prefs}\n"
            f"Recent User Topics: {topics}\n"
            f"Recent Turns:\n{recent_text}"
        )
