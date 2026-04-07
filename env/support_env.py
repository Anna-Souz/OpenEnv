import copy
import json
from typing import Tuple, Dict, Any, Union
from pydantic import ValidationError, TypeAdapter

from models.env_models import Action, Observation
from tasks.data import TASKS, USER_SIMULATOR, KNOWLEDGE_BASE
from graders.task_graders import grade_task

action_adapter = TypeAdapter(Action)

MAX_TOTAL_REWARD = 2.0  # Max possible dense reward for a perfect trace

class SupportEnv:
    def __init__(self, max_steps: int = 15):
        self.max_steps = max_steps
        self.task_id = "task1_easy"
        self.current_step = 0
        self.action_history = []
        self.conversation_history = []
        self.done = False
        self._last_obs = None
        self._ticket_info = {}
        self.step_rewards = []
        self.total_reward = 0.0

    def reset(self, task_id: str = "task1_easy", **kwargs) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self.task_id = task_id
        self.current_step = 0
        self.action_history = []
        self.step_rewards = []
        self.total_reward = 0.0
        self.done = False
        self._ticket_info = TASKS.get(self.task_id, TASKS["task1_easy"])
        
        system_initial_entry = f"User: {self._ticket_info['initial_message']}"
        self.conversation_history = [system_initial_entry]
        self._last_obs = Observation(
            ticket_id=self._ticket_info["id"],
            customer_message=self._ticket_info["initial_message"],
            last_action_result="Environment initialized. Please begin resolution.",
            conversation_history=copy.deepcopy(self.conversation_history),
            available_actions=["query_kb", "ask_user", "issue_refund", "escalate", "resolve"],
        )
        return self._last_obs.model_dump(), {"task_progress": 0.0, "mistakes": 0}

    def _get_repeat_count(self, action_dict: dict) -> int:
        count = 0
        # Check from back of history how many continuous times this same action dict was deployed
        for a in reversed(self.action_history):
            if a == action_dict:
                count += 1
            else:
                break
        return count

    def step(self, action: Union[Dict[str, Any], Action]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if self.done:
            return self._last_obs.model_dump(), 0.0, True, {"error": "Environment already done."}

        self.current_step += 1
        reward_val = 0.0
        done = False
        action_result_msg = ""
        info = {
            "task_progress": min(self.current_step / self.max_steps, 0.9),
            "mistakes": 0,
            "hints_used": False
        }

        # 1. Action Validation (Do NOT crash)
        try:
            if isinstance(action, dict):
                act_obj = action_adapter.validate_python(action)
                act_dict = act_obj.model_dump()
            else:
                act_dict = action.model_dump()
                action_adapter.validate_python(act_dict)  # Ensure deep validation
        except ValidationError as e:
            # Invalid action
            done = False
            reward_val = -0.5
            info["mistakes"] += 1
            action_result_msg = f"CRITICAL ERROR: Action schema validation failed. You must conform exactly to Action schemas. Detail: {str(e)[:200]}"
            self.conversation_history.append(f"Agent Action Error: Invalid Schema")
            self._update_obs(action_result_msg)
            self._record_step(reward_val)
            self._check_termination(info)
            return self._last_obs.model_dump(), reward_val, self.done, info

        self.action_history.append(act_dict)
        action_type = act_dict.get("action_type")

        # 2. Anti-Loop Penalty Scaling
        repeats = self._get_repeat_count(act_dict)
        if repeats > 1:
            penalty = -0.1 * repeats
            reward_val += penalty
            info["mistakes"] += 1
            action_result_msg = f"Error: Repeated action detected ({repeats} times). Penalty applied."
            self.conversation_history.append(f"Agent ({action_type}): [REPEATED ACTION]")
        else:
            # 3. Context-aware Rewards
            if action_type == "query_kb":
                q = act_dict.get("query", "").lower()
                found = False
                for k, v in KNOWLEDGE_BASE.items():
                    if k != "default" and k in q:
                        action_result_msg = f"KB Result for '{k}': {v}"
                        reward_val += 0.2
                        found = True
                        break
                if not found:
                    action_result_msg = KNOWLEDGE_BASE["default"]
                    reward_val -= 0.1 
                    info["mistakes"] += 1
                self.conversation_history.append(f"Agent (query_kb): {q}")
                self.conversation_history.append(f"System: {action_result_msg}")

            elif action_type == "ask_user":
                q = act_dict.get("question", "").lower()
                responses = USER_SIMULATOR.get(self.task_id, {})
                action_result_msg = responses.get("default", "I don't know what you mean.")
                for k, v in responses.items():
                    if k != "default" and k in q:
                        action_result_msg = v
                        reward_val += 0.2 # Strongly context-aware positive reward for correctly targeting missing pieces
                        break
                if action_result_msg == responses.get("default"):
                    reward_val -= 0.1 # Pointless question
                    info["mistakes"] += 1
                self.conversation_history.append(f"Agent (ask_user): {act_dict.get('question')}")
                self.conversation_history.append(f"User: {action_result_msg}")

            elif action_type == "issue_refund":
                amt = act_dict.get("amount", 0.0)
                txn = act_dict.get("transaction_id", "")
                self.conversation_history.append(f"Agent (issue_refund): {amt} for txn {txn}")
                action_result_msg = f"Refund of {amt} issued for {txn}. Note: Cannot be reversed."
                reward_val += 0.1 # Nominal progress
                
            elif action_type == "escalate":
                dept = act_dict.get("department")
                self.conversation_history.append(f"Agent (escalate): to {dept} reason {act_dict.get('reason')}")
                action_result_msg = f"Ticket escalated to {dept}."
                done = True

            elif action_type == "resolve":
                self.conversation_history.append(f"Agent (resolve): {act_dict.get('message')}")
                action_result_msg = "Ticket resolved."
                done = True
                
            else:
                reward_val -= 0.5
                info["mistakes"] += 1
                action_result_msg = "Error: Invalid or unknown action discriminator constraint failed."
                self.conversation_history.append(f"Agent: [INVALID ACTION]")

        self.done = done
        self._update_obs(action_result_msg)
        
        # 4. Final step computations
        if not self.done:
            self._check_termination(info)

        if self.done:
            final_grade = grade_task(self.task_id, self.action_history)
            info["final_grade_score"] = final_grade
            # Incremental dense reward upon completion directly linked to objective grade
            incremental_end_reward = final_grade * 1.5
            reward_val += incremental_end_reward
            info["task_progress"] = 1.0
            
        self._record_step(reward_val)
        return self._last_obs.model_dump(), float(reward_val), self.done, info

    def _update_obs(self, action_result_msg: str):
        self._last_obs = Observation(
            ticket_id=self._ticket_info["id"],
            customer_message=self._ticket_info["initial_message"],
            last_action_result=action_result_msg,
            conversation_history=copy.deepcopy(self.conversation_history),
            available_actions=["query_kb", "ask_user", "issue_refund", "escalate", "resolve"]
        )

    def _record_step(self, reward_val: float):
        self.step_rewards.append(reward_val)
        self.total_reward += reward_val

    def _check_termination(self, info: dict):
        if self.current_step >= self.max_steps:
            self.done = True
            info["termination_reason"] = "max_steps_reached"
            self._update_obs("Environment closed: Max steps reached.")
        
        if info.get("mistakes", 0) > 4:
            self.done = True
            info["termination_reason"] = "too_many_mistakes"
            self._update_obs("Environment closed: Invalid sequence threshold exceeded.")

    def state(self) -> Dict[str, Any]:
        """Full deterministic snapshot."""
        return {
            "task_id": self.task_id,
            "current_step": self.current_step,
            "done": self.done,
            "action_history": copy.deepcopy(self.action_history),
            "conversation_history": copy.deepcopy(self.conversation_history),
            "step_rewards": copy.deepcopy(self.step_rewards),
            "total_reward": self.total_reward,
            "last_obs": self._last_obs.model_dump() if self._last_obs else None
        }
