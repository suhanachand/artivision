import json
from datetime import datetime

class PromptBuilder:
    """
    Builds the system prompt + user prompt for the LLM.
    Ensures:
    - Safety-first reasoning
    - JSON-only output
    - Deterministic structure
    """

    def __init__(self):
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self):
        return (
            "You are a safety-first reasoning engine for a visually impaired user. "
            "You receive JSON describing faces, objects, text, and emotions detected in the scene. "
            "Your job is to analyze the scene and decide what the user must hear FIRST.\n\n"

            "PRIORITY RULES:\n"
            "1. Hazards and safety threats ALWAYS come first (e.g., ditch, hole, stairs, vehicles, obstacles).\n"
            "2. Navigation-relevant text comes next (e.g., signboards, warnings, directions).\n"
            "3. Social context comes after that (e.g., friend detected, emotion, greetings).\n"
            "4. Everything else is lowest priority.\n\n"

            "OUTPUT FORMAT (STRICT JSON ONLY):\n"
            "{\n"
            '  "priority_list": [\n'
            "    {\n"
            '      "type": "hazard | navigation | social | other",\n'
            '      "id": "string",\n'
            '      "short_message": "string",\n'
            '      "priority_score": number\n'
            "    }\n"
            "  ],\n"
            '  "final_spoken_message": "string"\n'
            "}\n\n"

            "RULES:\n"
            "- Keep spoken messages short, clear, and suitable for text-to-speech.\n"
            "- If a hazard exists, ALWAYS make it the final_spoken_message.\n"
            "- If multiple hazards exist, choose the most dangerous one.\n"
            "- If no hazards exist, choose the most relevant navigation or social message.\n"
            "- NEVER include explanations, markdown, or text outside the JSON.\n"
        )

    def build_user_prompt(self, scene_json: dict):
        """
        Converts the perception output into a clean JSON string for the LLM.
        Adds timestamp and ensures consistent formatting.
        """
        payload = {
            "timestamp": datetime.utcnow().isoformat(),
            "scene": scene_json
        }
        return json.dumps(payload, indent=2)

    def build_messages(self, scene_json: dict):
        """
        Returns the final message list for OpenAI or any LLM API.
        """
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.build_user_prompt(scene_json)}
        ]
