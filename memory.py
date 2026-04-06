# memory.py
class SessionMemory:
    def __init__(self):
        self.facts = []  # ["User prefers 2021 season", "Comparing Hamilton vs Verstappen"]

    def add(self, fact: str):
        self.facts.append(fact)

    def to_prompt(self) -> str:
        if not self.facts:
            return ""
        return "User context: " + "; ".join(self.facts[-5:])  # last 5 facts