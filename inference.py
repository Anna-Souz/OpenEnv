import os
import random
import json
import time
from openai import OpenAI
from env.support_env import SupportEnv

EPSILON = 1e-4


def _normalize_open_interval(score: float) -> float:
    """Clamp scores into the strict open interval (0, 1)."""
    return min(max(score, EPSILON), 1.0 - EPSILON)

def run_inference():
    # 1. Extreme Determinism
    random.seed(42)
    os.environ['PYTHONHASHSEED'] = str(42)
    
    api_key = os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY", "dummy")
    base_url = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
    model_name = os.getenv("MODEL_NAME", "openai/gpt-4o-mini")

    client = OpenAI(api_key=api_key, base_url=base_url)
    
    # 2. Strict Runtime Guards
    MAX_EVAL_SECONDS = 1200 # 20 mins exactly
    start_eval_time = time.time()
    
    env = SupportEnv(max_steps=15)
    tasks = ["task1_easy", "task2_medium", "task3_hard"]

    for task in tasks:
        print(f"[START] task={task} env=support_ticket_resolution model={model_name}")
        obs, info = env.reset(task_id=task)
        done = False
        
        while not done:
            if time.time() - start_eval_time > MAX_EVAL_SECONDS:
                print("Global timeout guard triggered. Exiting...")
                return

            prompt = f"Observation: {json.dumps(obs, indent=2)}\nChoose action strictly matching schema. Output JSON ONLY. e.g. {{\"action_type\": \"query_kb\", \"query\": \"refund\"}}"
            
            error_val = None
            action_fallback = {"action_type": "resolve", "message": "Failed fallback mapping"}
            
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a specialized support agent. Provide Raw JSON mapping exactly to the environment Action schemas only."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=250,
                    temperature=0.0,
                    seed=42, # strict evaluation requirements
                    timeout=30.0 # Timeout safeguard
                )
                action_text = response.choices[0].message.content.strip()
                
                # strip possible markdown
                if action_text.startswith("```"):
                   action_text = action_text.strip("` \n")
                   if action_text.startswith("json\n"):
                       action_text = action_text[5:]
                
                raw_act = json.loads(action_text)
                
            except Exception as e:
                error_val = str(e)
                raw_act = action_fallback

            # Send payload directly to step(), which natively traps Schema exceptions and avoids crashing.
            obs, reward, done, step_info = env.step(raw_act)
            
            action_dump_str = json.dumps(raw_act).replace('"', "'")
            # Exact format parsing constraint
            print(f"[STEP] step={env.current_step} action=\"{action_dump_str}\" reward={reward:.4f} done={str(done).lower()} error={error_val if error_val else 'None'}")

        # Final score calculated as per OpenEnv spec
        MAX_TOTAL_REWARD = 2.0
        final_score = sum(env.step_rewards) / MAX_TOTAL_REWARD
        final_score = _normalize_open_interval(final_score)
        
        success = final_score > 0.5
        print(f"[END] success={str(success).lower()} steps={env.current_step} score={final_score:.4f} rewards={json.dumps(env.step_rewards)}")

if __name__ == "__main__":
    run_inference()
