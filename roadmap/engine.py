"""Roadmap engine: understand a learning goal, retrieve matching topics, and plan them.

Pipeline
1. parse the message: goal text, hours per week, topics the learner already knows
2. retrieve: TF-IDF vector search over career goals and topics (cosine similarity)
3. expand prerequisites, drop what is already known, order topics so every
   prerequisite comes first (topological sort), and pack them into weeks
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parents[1] / "data" / "topics.json"
LEVEL_ORDER = {"beginner": 0, "intermediate": 1, "advanced": 2}

# Arabic (Egyptian and MSA) phrases mapped to English search terms
ARABIC = {
    "تعلم الآلة": "machine learning", "تعلم الاله": "machine learning", "ماشين ليرنينج": "machine learning",
    "تعلم عميق": "deep learning", "ديب ليرنينج": "deep learning", "ذكاء اصطناعي": "ai machine learning",
    "رؤية حاسوبية": "computer vision", "رؤية الكمبيوتر": "computer vision", "كمبيوتر فيجن": "computer vision",
    "معالجة اللغة": "nlp", "نماذج لغوية": "llm", "شات بوت": "chatbot rag", "وكلاء": "ai agents", "ايجنت": "ai agents",
    "بايثون": "python", "بيانات": "data", "تحليل بيانات": "data analysis", "عالم بيانات": "data scientist",
    "مواقع": "web developer", "ويب": "web", "جافاسكريبت": "javascript", "رياضيات": "math",
    "احصاء": "statistics", "إحصاء": "statistics", "جبر خطي": "linear algebra",
}
KNOW_MARKERS = r"(?:i know|i already know|familiar with|i've learned|i have learned|already|بعرف|أعرف|اعرف|عارف|خلصت|درست)"


ARABIC_HOURS = {"ساعتين": "2 hours", "ساعة واحدة": "1 hours", "ساعه": "1 hours", "تلات ساعات": "3 hours", "اربع ساعات": "4 hours"}


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word


def normalize(text: str) -> str:
    out = text.lower()
    for ar, en in {**ARABIC_HOURS, **ARABIC}.items():
        out = out.replace(ar, f" {en} ")
    return " ".join(_stem(w) for w in out.split())


@dataclass
class Request:
    goal: str
    hours_per_week: float = 8.0
    known: list[str] = field(default_factory=list)


@dataclass
class Step:
    topic: dict
    week_start: int
    week_end: int


@dataclass
class Roadmap:
    goal_title: str
    hours_per_week: float
    steps: list[Step]
    skipped: list[str]
    matches: list[tuple[str, float]]

    @property
    def weeks(self) -> int:
        return max((s.week_end for s in self.steps), default=0)

    @property
    def total_hours(self) -> int:
        return sum(s.topic["hours"] for s in self.steps)

    def markdown(self) -> str:
        lines = [f"# Roadmap: {self.goal_title}", "",
                 f"{len(self.steps)} topics, about {self.total_hours} hours, {self.weeks} weeks at {self.hours_per_week:g} h/week.", ""]
        if self.skipped:
            lines += [f"Skipped because you already know them: {', '.join(self.skipped)}.", ""]
        for i, s in enumerate(self.steps, 1):
            t = s.topic
            wk = f"week {s.week_start}" if s.week_start == s.week_end else f"weeks {s.week_start}-{s.week_end}"
            lines.append(f"## {i}. {t['title']} ({wk}, ~{t['hours']} h, {t['level']})")
            lines.append(t["summary"])
            for r in t["resources"]:
                lines.append(f"- [{r['title']}]({r['url']}) · {r['type']}")
            lines.append("")
        return "\n".join(lines)


class RoadmapEngine:
    def __init__(self, path: Path = DATA):
        kb = json.loads(Path(path).read_text(encoding="utf-8"))
        self.topics = {t["id"]: t for t in kb["topics"]}
        self.goals = kb["goals"]
        self.docs, self.doc_ids = [], []
        for gid, g in self.goals.items():
            self.doc_ids.append(("goal", gid))
            self.docs.append(f"{g['title']} {g['keywords']} " * 2)
        for tid, t in self.topics.items():
            self.doc_ids.append(("topic", tid))
            self.docs.append(f"{t['title']} {t['title']} {t['keywords']} {t['summary']}")
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([normalize(d) for d in self.docs])
        self.depth = {}
        for tid in self.topics:
            self._depth(tid)

    def _depth(self, tid: str) -> int:
        if tid not in self.depth:
            self.depth[tid] = 1 + max((self._depth(p) for p in self.topics[tid]["prereqs"]), default=-1)
        return self.depth[tid]

    # 1. parse
    def parse(self, message: str) -> Request:
        text = normalize(message)
        hours = 8.0
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:h|hrs?|hours?|hour|ساعة|ساعات|ساعه)(?=\W|$)", text)
        if m:
            hours = max(1.0, min(60.0, float(m.group(1))))
            if re.search(r"(?:a|per|/|كل|في ال)\s*(?:day|يوم)", text[m.end():m.end() + 12]):
                hours *= 7
        known = []
        for part in re.split(r"[.;\n،,]| but | and want | لكن | بس ", text):
            if re.search(KNOW_MARKERS, part):
                for tid, t in self.topics.items():
                    names = {t["title"].lower(), tid.replace("-", " ")} | set(t["keywords"].split()[:1])
                    if any(re.search(rf"\b{re.escape(n)}\b", part) for n in names if len(n) > 2):
                        known.append(tid)
        return Request(goal=text, hours_per_week=hours, known=sorted(set(known)))

    # 2. retrieve
    def search(self, query: str, k: int = 5) -> list[tuple[str, str, float]]:
        sims = cosine_similarity(self.vec.transform([normalize(query)]), self.matrix)[0]
        ranked = sorted(range(len(sims)), key=lambda i: -sims[i])[:k]
        return [(*self.doc_ids[i], float(sims[i])) for i in ranked if sims[i] > 0]

    # 3. plan
    def _closure(self, targets: list[str]) -> set[str]:
        seen, stack = set(), list(targets)
        while stack:
            t = stack.pop()
            if t not in seen:
                seen.add(t)
                stack.extend(self.topics[t]["prereqs"])
        return seen

    def _ordered(self, ids: set[str]) -> list[str]:
        remaining, done, out = set(ids), set(), []
        while remaining:
            ready = [t for t in remaining if all(p in done or p not in ids for p in self.topics[t]["prereqs"])]
            ready.sort(key=lambda t: (self.depth[t], LEVEL_ORDER[self.topics[t]["level"]], self.topics[t]["domain"], t))
            nxt = ready[0]
            out.append(nxt); done.add(nxt); remaining.discard(nxt)
        return out

    def plan(self, req: Request) -> Roadmap:
        hits = self.search(req.goal, k=6)
        if not hits:
            hits = [("goal", "ml-engineer", 0.0)]
        kind, best, _ = hits[0]
        if kind == "goal":
            title, targets = self.goals[best]["title"], list(self.goals[best]["targets"])
        else:
            topic_hits = [h for h in hits if h[0] == "topic" and h[2] >= hits[0][2] * 0.5][:3]
            targets = [h[1] for h in topic_hits]
            title = " + ".join(self.topics[t]["title"] for t in targets)
        known = self._closure(req.known)  # knowing a topic implies knowing its prerequisites
        needed = self._closure(targets) - known
        order = self._ordered(needed)
        steps, week, used = [], 1, 0.0
        for tid in order:
            h = self.topics[tid]["hours"]
            start = week + int(used // req.hours_per_week)
            used += h
            end = week + max(0, math.ceil(used / req.hours_per_week) - 1)
            steps.append(Step(self.topics[tid], start, end))
        skipped = [self.topics[t]["title"] for t in sorted(known & self._closure(targets))]
        return Roadmap(title, req.hours_per_week, steps, skipped, [(f"{k}:{i}", round(s, 3)) for k, i, s in hits])

    def roadmap_for(self, message: str) -> Roadmap:
        return self.plan(self.parse(message))
