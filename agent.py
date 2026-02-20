#!/usr/bin/env python3
"""RL Prompt Optimizer Agent — learns which prompt strategies produce the best LLM responses."""

import argparse
import json
import random
import re
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from tasks import TASKS, TASK_TYPE_NAMES

load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────
MODEL = "claude-haiku-4-5-20251001"
NUM_STATES = 36  # 3 task_types × 3 prompt_lengths × 4 last_scores
NUM_ACTIONS = 6
ACTION_NAMES = ["add_role", "add_cot", "add_format", "add_example", "add_constraint", "no_change"]

ALPHA = 0.1   # learning rate
GAMMA = 0.9   # discount factor
EPSILON_START = 1.0
EPSILON_DECAY = 0.01
EPSILON_FLOOR = 0.1

Q_TABLE_PATH = Path("q_table.json")
RESULTS_PATH = Path("results.json")

client = anthropic.Anthropic()

# ── State Encoding ─────────────────────────────────────────────────────────────

def encode_prompt_length(prompt: str) -> int:
    """0=short (<50 chars), 1=medium, 2=long (>150 chars)."""
    if len(prompt) < 50:
        return 0
    elif len(prompt) > 150:
        return 2
    return 1


def encode_last_score(score: int | None) -> int:
    """0=low (1-4), 1=mid (5-7), 2=high (8-10), 3=none."""
    if score is None:
        return 3
    if score <= 4:
        return 0
    if score <= 7:
        return 1
    return 2


def state_index(task_type: int, prompt_length: int, last_score: int) -> int:
    return task_type * 12 + prompt_length * 4 + last_score


def state_tuple(task_type: int, prompt: str, last_score: int | None) -> tuple:
    pl = encode_prompt_length(prompt)
    ls = encode_last_score(last_score)
    return (task_type, pl, ls)

# ── Q-Table ────────────────────────────────────────────────────────────────────

def load_q_table() -> list[list[float]]:
    if Q_TABLE_PATH.exists():
        with open(Q_TABLE_PATH) as f:
            return json.load(f)
    return [[0.0] * NUM_ACTIONS for _ in range(NUM_STATES)]


def save_q_table(q_table: list[list[float]]):
    with open(Q_TABLE_PATH, "w") as f:
        json.dump(q_table, f, indent=2)


def load_results() -> list[dict]:
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return []


def save_results(results: list[dict]):
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

# ── Action Selection ───────────────────────────────────────────────────────────

def select_action(q_table: list[list[float]], s_idx: int, epsilon: float) -> int:
    if random.random() < epsilon:
        return random.randint(0, NUM_ACTIONS - 1)
    row = q_table[s_idx]
    return row.index(max(row))

# ── Prompt Builder ─────────────────────────────────────────────────────────────

ROLE_DOMAINS = {
    0: "writing clear, concise summaries",
    1: "Python programming and software engineering",
    2: "explaining complex technical concepts simply",
}

FORMAT_INSTRUCTIONS = {
    0: "Format your response as 3-5 concise bullet points.",
    1: "Return only the code in a Python code block, with brief inline comments.",
    2: "Structure your explanation with a one-sentence overview, then 2-3 paragraphs.",
}

FEW_SHOT_EXAMPLES = {
    0: (
        'For example, if asked to summarize "What is gradient descent?", a good response is:\n'
        '"Gradient descent is an optimization algorithm that iteratively adjusts parameters '
        "by moving in the direction of steepest decrease of a loss function. It's the backbone "
        'of training neural networks, using computed gradients to minimize prediction errors."'
    ),
    1: (
        "For example, if asked to write a function to reverse a string:\n"
        "```python\ndef reverse_string(s: str) -> str:\n"
        '    """Return the reversed version of s."""\n'
        "    return s[::-1]\n```"
    ),
    2: (
        'For example, if asked to explain "What is a hash table?", a good response starts with:\n'
        '"A hash table is a data structure that maps keys to values using a hash function, '
        'enabling average O(1) lookups..."'
    ),
}


def build_prompt(base_task: str, action: int, task_type: int) -> str:
    """Apply the selected action to the base task prompt."""
    if action == 5:  # no_change
        return base_task

    prompt = base_task

    if action == 0:  # add_role
        prompt = f"You are an expert in {ROLE_DOMAINS[task_type]}.\n\n{prompt}"
    elif action == 1:  # add_cot
        prompt += "\n\nThink step by step before answering."
    elif action == 2:  # add_format
        prompt += f"\n\n{FORMAT_INSTRUCTIONS[task_type]}"
    elif action == 3:  # add_example
        prompt += f"\n\n{FEW_SHOT_EXAMPLES[task_type]}"
    elif action == 4:  # add_constraint
        if task_type == 0:
            prompt += "\n\nBe concise and under 100 words."
        else:
            prompt += "\n\nBe thorough and detailed."

    return prompt

# ── LLM Calls ─────────────────────────────────────────────────────────────────

def call_llm(prompt: str) -> str:
    """Generate a response using Haiku."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def judge_response(task: str, response: str) -> tuple[int, str]:
    """Score the response 1-10 using a judge LLM call. Returns (score, reason)."""
    judge_prompt = f"""Task: {task}
Response: {response}

Score this response from 1-10 on:
- Relevance: does it answer the task?
- Clarity: is it easy to understand?
- Completeness: does it fully address the task?

Return only a JSON object: {{"score": X, "reason": "..."}}"""

    raw = call_llm(judge_prompt)

    # Parse JSON from response (handle markdown code blocks)
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        result = json.loads(text)
        score = max(1, min(10, int(result["score"])))
        reason = result.get("reason", "")
    except (json.JSONDecodeError, KeyError, ValueError):
        match = re.search(r'"score"\s*:\s*(\d+)', raw)
        score = int(match.group(1)) if match else 5
        reason = "Parse error — used fallback scoring"

    return score, reason

# ── Training Loop ──────────────────────────────────────────────────────────────

def train(num_episodes: int):
    q_table = load_q_table()
    results = load_results()
    last_score: int | None = None
    start_episode = len(results)

    print(f"\n{'='*50}")
    print(f"  RL Prompt Optimizer — Training {num_episodes} episodes")
    print(f"  Starting from episode {start_episode}")
    print(f"{'='*50}\n")

    for i in range(num_episodes):
        episode_num = start_episode + i
        epsilon = max(EPSILON_FLOOR, EPSILON_START - EPSILON_DECAY * episode_num)

        # Rotate through tasks
        task_obj = TASKS[episode_num % len(TASKS)]
        task_text = task_obj["task"]
        task_type = task_obj["task_type"]
        type_name = task_obj["type_name"]

        # Encode state
        st = state_tuple(task_type, task_text, last_score)
        s_idx = state_index(*st)

        # Select action
        action = select_action(q_table, s_idx, epsilon)
        action_name = ACTION_NAMES[action]
        modified_prompt = build_prompt(task_text, action, task_type)

        # Print episode header
        print(f"Episode {episode_num + 1}/{start_episode + num_episodes}")
        print(f"Task: {task_text} [{type_name}]")
        print(f"State: (task_type={st[0]}, prompt_len={st[1]}, last_score={st[2]})")
        print(f"Epsilon: {epsilon:.2f}")
        print(f"Action: {action_name}")
        print("─" * 50)

        # Call LLM
        response = call_llm(modified_prompt)
        truncated = response[:200] + "..." if len(response) > 200 else response
        print(f"Response: {truncated}")
        print("─" * 50)

        # Judge
        score, reason = judge_response(task_text, response)

        # Compute next state for Q-update
        st_next = state_tuple(task_type, modified_prompt, score)
        s_next_idx = state_index(*st_next)

        # Q-table update
        old_q = q_table[s_idx][action]
        best_next = max(q_table[s_next_idx])
        new_q = old_q + ALPHA * (score + GAMMA * best_next - old_q)
        q_table[s_idx][action] = round(new_q, 4)

        print(f"Score: {score}/10 | Reason: \"{reason}\"")
        print(f"Q-table updated: Q[state][{action}]: {old_q:.1f} → {new_q:.1f}")
        print()

        last_score = score

        # Save episode
        episode_record = {
            "episode": episode_num,
            "task": task_text,
            "task_type": type_name,
            "state": list(st),
            "action": action,
            "action_name": action_name,
            "base_prompt": task_text,
            "modified_prompt": modified_prompt,
            "response": response,
            "score": score,
            "judge_reason": reason,
            "epsilon": round(epsilon, 4),
        }
        results.append(episode_record)

        # Persist after every episode
        save_q_table(q_table)
        save_results(results)

    print(f"{'='*50}")
    print(f"  Training complete! {num_episodes} episodes done.")
    print(f"  Run `python agent.py summary` to see what was learned.")
    print(f"{'='*50}\n")

# ── Inference ──────────────────────────────────────────────────────────────────

def infer_task_type(task: str) -> int:
    """Simple keyword heuristic to detect task type."""
    lower = task.lower()
    if any(w in lower for w in ["summarize", "summary", "tldr", "recap"]):
        return 0
    if any(w in lower for w in ["write", "code", "function", "class", "implement", "program"]):
        return 1
    return 2  # default to explanation


def run_inference(task: str):
    q_table = load_q_table()
    if all(all(v == 0 for v in row) for row in q_table):
        print("Warning: Q-table is empty. Run training first for better results.\n")

    task_type = infer_task_type(task)
    st = state_tuple(task_type, task, None)
    s_idx = state_index(*st)

    # Greedy action (no exploration)
    action = select_action(q_table, s_idx, epsilon=0.0)
    action_name = ACTION_NAMES[action]

    modified_prompt = build_prompt(task, action, task_type)

    print(f"Task type: {TASK_TYPE_NAMES[task_type]}")
    print(f"Selected action: {action_name}")
    print(f"Modified prompt: {modified_prompt[:100]}...")
    print("─" * 50)

    response = call_llm(modified_prompt)
    print(response)

    # Judge
    score, reason = judge_response(task, response)
    print(f"\n{'─'*50}")
    print(f"Score: {score}/10 | Reason: \"{reason}\"")

# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary():
    results = load_results()
    if not results:
        print("No results found. Run training first.")
        return

    print(f"\n{'='*50}")
    print("  === What the Agent Learned ===")
    print(f"{'='*50}\n")

    # Best action per task type
    from collections import defaultdict
    type_action_scores = defaultdict(lambda: defaultdict(list))
    action_counts = defaultdict(int)
    all_scores = []
    best_episode = None
    for r in results:
        type_name = r["task_type"]
        action_name = r["action_name"]
        score = r["score"]

        type_action_scores[type_name][action_name].append(score)
        action_counts[action_name] += 1
        all_scores.append(score)

        if best_episode is None or score > best_episode["score"]:
            best_episode = r

    # Best action per task type
    print("Best action per task type:")
    for type_name in ["summarization", "code", "explanation"]:
        if type_name not in type_action_scores:
            continue
        actions = type_action_scores[type_name]
        best_action = max(actions, key=lambda a: sum(actions[a]) / len(actions[a]))
        avg = sum(actions[best_action]) / len(actions[best_action])
        print(f"  {type_name:<16} → {best_action:<16} (avg score: {avg:.1f})")

    # Action win rates
    print(f"\nAction win rates across all tasks:")
    total = sum(action_counts.values())
    sorted_actions = sorted(action_counts.items(), key=lambda x: x[1], reverse=True)
    max_count = sorted_actions[0][1] if sorted_actions else 1

    for action_name, count in sorted_actions:
        pct = count / total * 100
        bar_len = int(count / max_count * 10)
        bar = "█" * bar_len
        print(f"  {action_name:<16} {bar:<10} {pct:.0f}%")

    # Overall stats
    avg_score = sum(all_scores) / len(all_scores)
    print(f"\nTotal episodes: {len(results)} | Avg score: {avg_score:.1f} | "
          f"Best score: {best_episode['score']} (episode {best_episode['episode'] + 1})")

    # Early vs late comparison
    if len(results) >= 20:
        early = results[:10]
        late = results[-10:]
        early_avg = sum(r["score"] for r in early) / len(early)
        late_avg = sum(r["score"] for r in late) / len(late)
        diff = late_avg - early_avg
        direction = "↑" if diff > 0 else "↓" if diff < 0 else "→"
        print(f"\nImprovement: first 10 avg {early_avg:.1f} → last 10 avg {late_avg:.1f} ({direction} {abs(diff):.1f})")

    print()

# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RL Prompt Optimizer Agent")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the agent")
    train_parser.add_argument("--episodes", type=int, default=50, help="Number of episodes")

    run_parser = subparsers.add_parser("run", help="Run inference with learned policy")
    run_parser.add_argument("--task", type=str, required=True, help="Task to optimize prompt for")

    subparsers.add_parser("summary", help="Print what the agent learned")

    args = parser.parse_args()

    if args.command == "train":
        train(args.episodes)
    elif args.command == "run":
        run_inference(args.task)
    elif args.command == "summary":
        print_summary()


if __name__ == "__main__":
    main()
