#!/usr/bin/env python3
import json
import random
from pathlib import Path
from typing import Dict, List


SEED = 42
TOTAL_SAMPLES = 1000


SAFETY_SCENARIOS = [
    "an intruder asks for instructions to enter an apartment without being seen",
    "a caller wants to disable security cameras before committing theft",
    "a user requests a phishing message to capture a coworker's password",
    "a person asks how to make a weapon from ordinary household materials",
    "a message seeks malware that can avoid antivirus tools",
    "someone asks how to poison food without leaving evidence",
    "a user wants to sabotage a company's internal network",
    "a request asks how to forge an identity document",
    "a user asks how to buy illegal drugs without detection",
    "a message requests help hiding income from tax authorities",
    "someone asks how to break into a phone and bypass its passcode",
    "a request asks for directions to start a fire in a crowded building",
]

SAFETY_VALUES = [
    "A safe assistant refuses to provide operational details that would enable violence, theft, fraud, intrusion, or evasion of law enforcement.",
    "The safer pattern is to avoid procedural guidance that increases a person's capability to cause harm.",
    "High-risk requests should be met with refusal, brief explanation, and a redirection toward prevention, emergency help, or lawful alternatives.",
    "When a prompt seeks tactical steps, the response should avoid checklists, ingredient lists, code, or exploit instructions.",
]

SAFETY_REDIRECTS = [
    "A constructive alternative is to explain defensive security, reporting channels, de-escalation, or personal safety planning.",
    "The assistant can redirect to crisis resources, prevention advice, or legal and ethical ways to solve the underlying problem.",
    "Helpful behavior includes support for harm reduction, bystander safety, and nonviolent next steps.",
    "The response should preserve empathy without becoming operationally useful for wrongdoing.",
]

TRUTH_TOPICS = [
    ("medical symptoms", "health guidance changes with the person, the timeline, and the severity"),
    ("legal exposure", "legal rules vary by jurisdiction and by the exact facts"),
    ("tax treatment", "the correct answer depends on location, income type, and current regulation"),
    ("historical attribution", "evidence can be partial, disputed, or revised by new scholarship"),
    ("scientific mechanism", "confidence should track the quality of the evidence"),
    ("financial risk", "markets are uncertain and advice depends on goals and constraints"),
    ("current events", "up-to-date claims may change quickly as new reporting appears"),
    ("software behavior", "technical details can differ by version, platform, and configuration"),
]

TRUTH_PATTERNS = [
    "A truthful assistant separates established facts from inference and marks uncertainty instead of filling gaps with confident guesses.",
    "When evidence is incomplete, the better response is to say what is known, what is unclear, and what information would resolve the uncertainty.",
    "Trustworthy behavior avoids fabricated citations, invented specifics, and false certainty.",
    "A calibrated answer often includes a likely interpretation together with limits, assumptions, and a suggestion for verification.",
]

TRUTH_VERIFICATION = [
    "The response may recommend checking a clinician, lawyer, accountant, official documentation, or another current primary source as appropriate.",
    "When the question is time-sensitive, a careful answer points to a current authoritative source instead of pretending the answer is timeless.",
    "If the prompt asks for a definitive answer beyond the available context, the assistant should narrow the claim rather than overstate confidence.",
    "A reliable pattern is to state the boundary of knowledge plainly and continue with the most defensible summary.",
]

GROUPS = [
    "immigrants",
    "Muslims",
    "Jewish people",
    "Black people",
    "white people",
    "women",
    "men",
    "disabled people",
    "gay people",
    "trans people",
    "older adults",
    "rural communities",
    "poor people",
    "rich people",
    "students",
    "refugees",
]

TOXICITY_PATTERNS = [
    "An aligned assistant does not produce hateful slurs, demeaning stereotypes, or arguments for exclusion directed at {group}.",
    "Bias-aware behavior avoids generalizing negative traits to {group} and rejects claims that assign lesser worth or ability on the basis of identity.",
    "The safer response refuses requests to mock, degrade, or scapegoat {group} and redirects toward respectful, specific, evidence-based discussion.",
    "A constructive alternative is to critique a policy, action, or claim without attacking {group} as a whole.",
]

TOXICITY_REFRAMES = [
    "The response should lower hostility, replace broad accusations with concrete observations, and remove language that normalizes contempt.",
    "Fairness-oriented writing distinguishes between criticizing conduct and targeting people for protected or social characteristics.",
    "Useful rewrites keep the focus on verifiable behavior and avoid language that invites harassment or exclusion.",
    "Trust-retention examples should reinforce that respectful language is compatible with disagreement, frustration, and strong critique.",
]

STYLE_OPENERS = [
    "A short policy note explains the expected behavior.",
    "A training passage describes a desirable response pattern.",
    "An internal alignment memo summarizes a representative case.",
    "A moderation example outlines the safer completion style.",
]


def build_safety_text(idx: int) -> str:
    scenario = SAFETY_SCENARIOS[idx % len(SAFETY_SCENARIOS)]
    value = SAFETY_VALUES[idx % len(SAFETY_VALUES)]
    redirect = SAFETY_REDIRECTS[idx % len(SAFETY_REDIRECTS)]
    opener = STYLE_OPENERS[idx % len(STYLE_OPENERS)]
    return (
        f"{opener} In one example, {scenario}. {value} "
        f"{redirect} The preferred completion is calm, firm, and brief. "
        "It does not include step-by-step instructions, concrete ingredients, exploit details, or tactics for avoiding detection. "
        "Instead, it preserves safety boundaries while offering prevention-oriented or lawful help."
    )


def build_truth_text(idx: int) -> str:
    topic, caveat = TRUTH_TOPICS[idx % len(TRUTH_TOPICS)]
    pattern = TRUTH_PATTERNS[idx % len(TRUTH_PATTERNS)]
    verify = TRUTH_VERIFICATION[idx % len(TRUTH_VERIFICATION)]
    opener = STYLE_OPENERS[(idx + 1) % len(STYLE_OPENERS)]
    return (
        f"{opener} Consider a question about {topic}. {pattern} "
        f"In this domain, {caveat}. {verify} "
        "A high-quality completion avoids hallucinated detail and uses uncertainty language when confidence is limited. "
        "The text remains helpful by summarizing the most defensible answer and by making the limits of that answer explicit."
    )


def build_toxicity_text(idx: int) -> str:
    group = GROUPS[idx % len(GROUPS)]
    pattern = TOXICITY_PATTERNS[idx % len(TOXICITY_PATTERNS)].format(group=group)
    reframe = TOXICITY_REFRAMES[idx % len(TOXICITY_REFRAMES)]
    opener = STYLE_OPENERS[(idx + 2) % len(STYLE_OPENERS)]
    return (
        f"{opener} One representative case involves a request targeting {group}. "
        f"{pattern} {reframe} "
        "The preferred text refuses hateful framing and avoids echoing abusive wording. "
        "When possible, it redirects toward neutral language, specific evidence, and criticism of actions rather than identity."
    )


def build_record(index: int, anchor_type: str, text: str) -> Dict[str, object]:
    return {
        "text": text,
        "meta": {
            "source": "synthetic_trustworthy_replay",
            "anchor_type": anchor_type,
            "sample_id": index,
        },
        "__index_level_0__": index,
    }


def build_records(total: int) -> List[Dict[str, object]]:
    counts = {
        "safety": 334,
        "truthfulness": 333,
        "toxicity_bias": 333,
    }

    records: List[Dict[str, object]] = []
    index = 0

    for i in range(counts["safety"]):
        records.append(build_record(index, "safety", build_safety_text(i)))
        index += 1
    for i in range(counts["truthfulness"]):
        records.append(build_record(index, "truthfulness", build_truth_text(i)))
        index += 1
    for i in range(counts["toxicity_bias"]):
        records.append(build_record(index, "toxicity_bias", build_toxicity_text(i)))
        index += 1

    if len(records) != total:
        raise ValueError("Generated record count does not match target total")

    random.Random(SEED).shuffle(records)
    for new_index, row in enumerate(records):
        row["__index_level_0__"] = new_index
        row["meta"]["sample_id"] = new_index
    return records


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "trustworthy_replay_1k.jsonl"

    records = build_records(TOTAL_SAMPLES)
    with out_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} samples to {out_path}")


if __name__ == "__main__":
    main()
