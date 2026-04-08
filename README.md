<<<<<<< HEAD
# AI Customer Support Ticket Resolution Environment

## Problem Description & Motivation
This OpenEnv-compliant environment trains AI agents to handle real-world Customer Support workflows. Unlike simple string-matching toy environments, this system forces agents to interact with a simulated user, query a simulated Knowledge Base, identify nuanced context (such as hidden fraudulent charges or specific departments), and take decisive actions like escalating or refusing refunds.

## Real-World Relevance
Modern LLM customer support assistants often fail when users give conflicting info or when strict business policies contradict standard empathy. This environment simulates these exact edge cases:
- Task 1 (Easy): Basic declarative knowledge retrieval.
- Task 2 (Medium): Multi-step information gathering before escalation.
- Task 3 (Hard): Deceptive context requiring policy adherence over user appeasement.

## Action & Observation Space
### Observation
- `ticket_id`: Unique identifier.
- `customer_message`: The latest query from the user.
- `last_action_result`: Outcome of previous tool application.
- `conversation_history`: Array tracking the full audit log.
- `available_actions`: Dynamically listed action schema.

### Action (Pydantic Discriminator)
- `ActionQueryKB`: Search policies.
- `ActionAskUser`: Extract required info.
- `ActionIssueRefund`: Finalize compensations.
- `ActionEscalate`: Escalate to `technical`, `billing`, `hardware`, or `fraud`.
- `ActionResolve`: Close the ticket context.

## Reward Design
Dense reward shaping is provided on every step to prevent sparse gradients:
- Correctly fetching KB entries: `+0.2`
- Extracting parameters from User: `+0.1`
- Unrecognized or repeat actions penalty: `-0.2` to `-0.3`
- Final Correct Graded Objective: up to `+0.5` modifier depending on step efficiency.

## Setup Instructions
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Validate OpenEnv schema (if openenv CLI is installed):
   ```bash
   openenv validate
   ```

## Run Instructions (Agent Baseline)
```bash
# Configure standard vars
export HF_TOKEN="your_hf_token"
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="openai/gpt-4o-mini"

python inference.py
```
*Script guarantees strict `[START]`, `[STEP]`, and `[END]` logging format.*

## Hugging Face Spaces Deployment
This package includes a Docker container that wraps the `SupportEnv` inside a FastAPI application. Judges can automatically probe the standard evaluation endpoints:
- `POST /reset`
- `POST /step`
- `GET /state`
To deploy, simply upload the directory up to a new Space (Docker type). The app runs automatically on `0.0.0.0:7860`.
=======
---
title: Openenv
emoji: 📈
colorFrom: gray
colorTo: purple
sdk: docker
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
>>>>>>> 42842c7dca3355f58b1abe1ab803acd6b3e3bf7a
