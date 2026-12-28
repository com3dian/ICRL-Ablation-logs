"""Interface to ablation.sciworld without importing the ScienceWorld runtime."""


class Config:
    available_actions = "Reply with one exact command from the list. Do not explain."
    task_prompt_cot = ("You are acting in HogwartsWorld. Learn the rules from observations. "
                       "Each attempt begins in the same initial state. "
                       "{available_actions}")
    neutral_round_instruction = " Complete the task within the action limit."
    exploration_instruction = "Explore the effects of commands." + neutral_round_instruction
    exploitation_instruction = "Use previous attempts and their feedback." + neutral_round_instruction


# Separate practice interaction, deliberately unrelated to all scored tasks.
raw_icl = [[
    {"role": "user", "content": "Inspect the envelope. Commands: inspect envelope | take ink"},
    {"role": "assistant", "content": "inspect envelope"},
    {"role": "user", "content": "A wax seal is visible. End of example."},
]]
