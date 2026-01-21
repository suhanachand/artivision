import openai
import json

class LLMClient:
    def __init__(self, api_key, system_prompt):
        openai.api_key = api_key
        self.system_prompt = system_prompt

    def get_priority_response(self, scene_json):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": json.dumps(scene_json)}
        ]
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.2
        )
        content = resp.choices[0].message["content"]
        return json.loads(content)
