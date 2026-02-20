# promptmaxxing — RL Prompt Optimizer Agent

A reinforcement learning agent that discovers which prompt engineering strategies (role-setting, chain-of-thought, formatting instructions, few-shot examples, constraints) produce the best LLM responses for different task types. The agent runs episodes where it selects a prompt modification, calls an LLM, scores the response with a judge, and updates a Q-table — getting measurably better at prompt construction over time. No neural networks, no fine-tuning — just tabular Q-learning applied to prompt engineering.

## Architecture

```
┌─────────────┐    ┌───────────────┐    ┌─────────┐    ┌──────────────────┐
│  Task Input  │───▶│ State Encoder │───▶│ Q-Agent │───▶│ Action Selection │
└─────────────┘    └───────────────┘    └─────────┘    └────────┬─────────┘
                                                                │
                                                     ┌──────────▼──────────┐
                                                     │   Prompt Builder    │
                                                     └──────────┬──────────┘
                                                                │
                   ┌───────────────┐    ┌───────────┐    ┌──────▼──────┐
                   │ Q-Table Update│◀───│  Reward   │◀───│  LLM Call   │
                   └───────┬───────┘    └─────▲─────┘    │  (Haiku)    │
                           │                  │          └──────┬──────┘
                    ┌──────▼──────┐    ┌──────┴──────┐         │
                    │   Persist   │    │ Judge LLM   │◀────────┘
                    │ q_table.json│    │  Scoring     │
                    └─────────────┘    └─────────────┘
```

## Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/)

## Setup

```bash
# Clone and navigate to the project
cd promptmaxxing

# Install dependencies
pip install anthropic python-dotenv

# Set your API key
cp .env.example .env
# Edit .env and paste your ANTHROPIC_API_KEY
```

## Usage

### Train the agent

```bash
python3 agent.py train --episodes 50
```

### Run inference with the learned policy

```bash
python3 agent.py run --task "Explain how transformers work"
```

### View what the agent learned

```bash
python3 agent.py summary
```

## Example Output

### Training

```
Episode 14/50
Task: Write a Python function to flatten a nested list [code]
State: (task_type=1, prompt_len=0, last_score=3)
Epsilon: 0.62 → Exploring
Action: add_cot
──────────────────────────────────────────────────
Response: def flatten(lst): result = [] for item in lst: if isinstance(item, list): result.extend(flatten(ite...
──────────────────────────────────────────────────
Score: 8/10 | Reason: "Clear and correct recursive solution with explanation"
Q-table updated: Q[state][1]: 4.2 → 5.1
```

### Summary

```
==================================================
  === What the Agent Learned ===
==================================================

Best action per task type:
  summarization    → add_format      (avg score: 7.8)
  code             → add_cot         (avg score: 8.4)
  explanation      → add_role        (avg score: 7.1)

Action win rates across all tasks:
  add_cot          ██████████ 34%
  add_role         ███████    24%
  add_format       █████      18%
  add_example      ████       14%
  add_constraint   ██          7%
  no_change        █           3%

Total episodes: 50 | Avg score: 7.3 | Best score: 9 (episode 41)

Improvement: first 10 avg 6.2 → last 10 avg 7.8 (↑ 1.6)
```

## What the Agent Learns

After training, the agent typically discovers patterns like:

- **Code tasks** benefit most from **chain-of-thought** (`add_cot`) — asking the LLM to think step-by-step produces more structured, correct code with better error handling.
- **Summarization tasks** improve with **format instructions** (`add_format`) — bullet points force concise, organized output instead of rambling paragraphs.
- **Explanation tasks** respond well to **role-setting** (`add_role`) — framing the LLM as an expert produces more authoritative, well-structured explanations.
- **No change** (raw prompts) consistently scores lowest, validating that prompt engineering adds real value.

These patterns emerge from the Q-table values — the agent doesn't "know" prompt engineering, it discovers effective strategies through trial and reward.

## State Space

The agent encodes each situation as a 3-dimensional state:

| Dimension | Values | Description |
|-----------|--------|-------------|
| task_type | 0, 1, 2 | summarization, code, explanation |
| prompt_length | 0, 1, 2 | short (<50), medium, long (>150 chars) |
| last_score | 0, 1, 2, 3 | low (1-4), mid (5-7), high (8-10), none |

**Total: 36 states** → Q-table is 36 × 6.

## Action Space

| ID | Name | Effect |
|----|------|--------|
| 0 | add_role | Prepend domain expert role |
| 1 | add_cot | Append "Think step by step" |
| 2 | add_format | Append format instruction |
| 3 | add_example | Inject few-shot example |
| 4 | add_constraint | Add conciseness/thoroughness constraint |
| 5 | no_change | Use base prompt as-is |

## Q-Learning Parameters

| Parameter | Value |
|-----------|-------|
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.9 |
| Epsilon (start) | 1.0 |
| Epsilon (decay) | 0.01 per episode |
| Epsilon (floor) | 0.1 |

## File Structure

```
promptmaxxing/
├── agent.py          # All logic — training loop, Q-agent, prompt builder, judge
├── tasks.py          # Hardcoded task definitions
├── q_table.json      # Persisted Q-table (auto-generated)
├── results.json      # Episode history (auto-generated)
├── .env              # ANTHROPIC_API_KEY (not committed)
├── .env.example      # Template for .env
├── .gitignore
└── README.md
```
