# Task definitions for RL Prompt Optimizer

TASK_TYPE_NAMES = {
    0: "summarization",
    1: "code",
    2: "explanation"
}

TASKS = [
    {
        "task": "Summarize the concept of transformer attention mechanisms",
        "task_type": 0,
        "type_name": "summarization"
    },
    {
        "task": "Summarize the tradeoffs between SQL and NoSQL databases",
        "task_type": 0,
        "type_name": "summarization"
    },
    {
        "task": "Summarize what reinforcement learning is",
        "task_type": 0,
        "type_name": "summarization"
    },
    {
        "task": "Write a Python function to flatten a nested list",
        "task_type": 1,
        "type_name": "code"
    },
    {
        "task": "Write a Python decorator that retries a function 3 times on failure",
        "task_type": 1,
        "type_name": "code"
    },
    {
        "task": "Write a function to parse a JWT token without libraries",
        "task_type": 1,
        "type_name": "code"
    },
    {
        "task": "Write a rate limiter class in Python",
        "task_type": 1,
        "type_name": "code"
    },
    {
        "task": "Explain how backpropagation works",
        "task_type": 2,
        "type_name": "explanation"
    },
    {
        "task": "Explain the CAP theorem",
        "task_type": 2,
        "type_name": "explanation"
    },
    {
        "task": "Explain why P vs NP matters",
        "task_type": 2,
        "type_name": "explanation"
    }
]
