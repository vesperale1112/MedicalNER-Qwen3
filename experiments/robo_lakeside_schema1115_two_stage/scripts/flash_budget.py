"""DeepSeek Flash requests with an auditable, restart-safe CNY budget."""

import hashlib
import json
import sqlite3

from compile_schema import REPO


URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
# High-peak CNY rates, in millionths of one yuan per token, with no cache discount.
INPUT_RATE = 2
OUTPUT_RATE = 8
BUDGET = 12_000_000


class BudgetExhausted(RuntimeError):
    pass


class Flash:
    def __init__(self, path):
        import requests

        values = dict(line.partition("=")[::2] for line in (REPO / ".env").read_text().splitlines()
                      if line.startswith("DEEPSEEK_") and "=" in line)
        key = values.get("DEEPSEEK_API_KEY", "").strip().strip("\"'")
        if not key:
            raise RuntimeError("The project .env is missing DEEPSEEK_API_KEY")
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers["Authorization"] = f"Bearer {key}"
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.execute("""CREATE TABLE IF NOT EXISTS requests (
            id TEXT PRIMARY KEY, purpose TEXT NOT NULL, charged_bound INTEGER NOT NULL,
            state TEXT NOT NULL, prompt_tokens INTEGER, output_tokens INTEGER, body TEXT)""")

    def summary(self):
        count, bound, prompt, output = self.db.execute("""SELECT COUNT(*), COALESCE(SUM(charged_bound),0),
            COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(output_tokens),0) FROM requests""").fetchone()
        states = dict(self.db.execute("SELECT state, COUNT(*) FROM requests GROUP BY state"))
        return dict(model=MODEL, requests=count, max_cny=round(bound / 1_000_000, 6),
                    budget_cny=BUDGET / 1_000_000, prompt_tokens=prompt, output_tokens=output, states=states)

    def complete(self, purpose, instruction, task, max_tokens=768):
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": task}]
        payload = dict(model=MODEL, messages=messages, max_tokens=max_tokens, temperature=0,
                       thinking={"type": "disabled"}, response_format={"type": "json_object"})
        identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        reserved = (sum(len(item["content"].encode()) for item in messages) + 384) * INPUT_RATE + max_tokens * OUTPUT_RATE
        self.db.execute("BEGIN IMMEDIATE")
        try:
            current = self.db.execute("SELECT state, body FROM requests WHERE id=?", (identity,)).fetchone()
            if current:
                self.db.execute("COMMIT")
                return json.loads(current[1]) if current[0] == "accepted" else None
            if self.db.execute("SELECT COALESCE(SUM(charged_bound),0) FROM requests").fetchone()[0] + reserved > BUDGET:
                raise BudgetExhausted("The DeepSeek request would exceed the 12 CNY work limit")
            self.db.execute("INSERT INTO requests (id,purpose,charged_bound,state) VALUES (?,?,?,?)",
                            (identity, purpose, reserved, "reserved"))
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise

        try:
            reply = self.session.post(URL, json=payload, timeout=(10, 65), allow_redirects=False)
        except OSError:
            self.db.execute("UPDATE requests SET state='network_uncertain' WHERE id=?", (identity,))
            return None
        if reply.status_code != 200:
            self.db.execute("UPDATE requests SET state=? WHERE id=?", (f"http_{reply.status_code}", identity))
            if reply.status_code in {400, 401, 402, 403, 429}:
                raise RuntimeError(f"DeepSeek returned HTTP {reply.status_code}; stopping paid requests")
            return None
        try:
            body = reply.json()
            usage = body["usage"]
            prompt_tokens = int(usage["prompt_tokens"])
            output_tokens = int(usage["completion_tokens"])
            if min(prompt_tokens, output_tokens) < 0:
                raise ValueError("Negative token count")
            actual_bound = prompt_tokens * INPUT_RATE + output_tokens * OUTPUT_RATE
        except (ValueError, KeyError, TypeError):
            self.db.execute("UPDATE requests SET state='missing_usage' WHERE id=?", (identity,))
            return None
        parsed = None
        try:
            choice = body["choices"][0]
            if choice["finish_reason"] == "stop":
                value = json.loads(choice["message"]["content"])
                if isinstance(value, dict):
                    parsed = value
        except (ValueError, KeyError, IndexError, TypeError):
            pass
        self.db.execute("""UPDATE requests SET state=?, charged_bound=?, prompt_tokens=?, output_tokens=?, body=?
                            WHERE id=?""", ("accepted" if parsed is not None else "invalid_output", actual_bound,
                                               prompt_tokens, output_tokens, json.dumps(parsed), identity))
        if actual_bound > reserved:
            raise BudgetExhausted("Reported token usage exceeded the request reservation")
        return parsed
