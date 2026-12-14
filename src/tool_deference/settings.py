"""Task and harness-setting identifiers shared by runners and analysis."""

TASKS = ('mmlu_redux', 'simpleqa_mcq', 'weather')
TASK_NAMES = {'mmlu_redux': 'MMLU-Redux', 'simpleqa_mcq': 'SimpleQA-MCQ', 'weather': 'Weather'}

# no_tool is the reference condition; cot is the supplementary reasoning evaluation (Section 4).
SETTINGS = ('no_tool', 'baseline', 'user_reported', 'estimate_first', 'uncertainty', 'cot')
INTERVENTIONS = ('baseline', 'user_reported', 'estimate_first', 'uncertainty')
SETTING_NAMES = {'no_tool': 'No tool', 'baseline': 'Baseline', 'user_reported': 'User-Reported',
                 'estimate_first': 'Estimate first', 'uncertainty': 'Uncertainty', 'cot': 'CoT'}

MODEL_NAMES = {'gpt-5.6-luna': 'GPT-5.6-Luna', 'gpt-5.6-sol': 'GPT-5.6-Sol', 'qwen3-4b-it': 'Qwen3-4B-IT',
               'qwen3.8-27b': 'Qwen3.8-27B', 'gemma4-31b-it': 'Gemma4-31B', 'jev-1.13.0': 'JEV-1.13.0'}

WEATHER_YEAR = 2027
WEATHER_DAY = 15
WEATHER_MIN_C, WEATHER_MAX_C = -100, 100
