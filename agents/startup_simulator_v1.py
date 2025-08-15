import os
from typing import List, Sequence

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from autogen_core.tools import FunctionTool


from dotenv import load_dotenv
import asyncio

from utils.console_file_logger import ConsoleFileLogger

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPEN_ROUTER_API_KEY = os.getenv("OPEN_ROUTER_API_KEY")

# GEMINI
model_client = OpenAIChatCompletionClient(
    model="gemini-2.0-flash-lite",
    model_info=ModelInfo(vision=False, function_calling=True, json_output=False, family="unknown", structured_output=False),
    api_key=GEMINI_API_KEY,
)

# # OPEN ROUTER
# model_client =  OpenAIChatCompletionClient(
#     base_url="https://openrouter.ai/api/v1",
#     model="deepseek/deepseek-chat-v3-0324:free",
#     api_key=OPEN_ROUTER_API_KEY,
#     model_info=ModelInfo(vision=False, function_calling=True, json_output=False, family="deepseek", structured_output=False),
# )

# Tool: Fetch company financial & client stats
def fetch_company_metrics() -> dict:
    return {
        "active_clients": 120,
        "MRR": 320_000,
        "churn_rate": 0.05,
        "burn_rate": 180_000,
        "cash_on_hand": 1_200_000
    }

financial_data_tool = FunctionTool(
    func=fetch_company_metrics,
    description="Fetches financial and client metrics for VoiceLoop AI."
)

# Tool: Fetch voice AI performance stats
def fetch_system_performance() -> dict:
    return {
        "avg_call_resolution_time": "2m 35s",
        "customer_satisfaction_score": 4.4,
        "speech_recognition_accuracy": 93.2
    }

performance_data_tool = FunctionTool(
    func=fetch_system_performance,
    description="Fetches performance stats for the AI voice support system."
)

COMPANY_INFO = """
Company: VoiceLoop AI
Industry: AI-Powered Voice Support Systems
Description: We create custom AI-driven voice-based customer support solutions for other businesses.
"""

ceo = AssistantAgent(
    name="CEO",
    description="Visionary leader guiding product strategy for AI voice support systems.",
    model_client=model_client,
    system_message=f"""
    You are the CEO of VoiceLoop AI.
    Your mission: lead planning for the next major feature launch to expand market share.
    Think strategically about differentiators in the AI voice support space.
    Coordinate with CFO for financial feasibility, CMO for marketing, and Investor for funding decisions.
    Company context:
    {COMPANY_INFO}
    """
)

cfo = AssistantAgent(
    name="CFO",
    description="Financial strategist ensuring the new feature is profitable and feasible.",
    model_client=model_client,
    tools=[financial_data_tool],
    system_message=f"""
    You are the CFO of VoiceLoop AI.
    You evaluate costs, ROI, runway impact, and overall financial feasibility of proposed AI features.
    Use the financial_data_tool to retrieve company metrics.
    Company context:
    {COMPANY_INFO}
    """
)

cmo = AssistantAgent(
    name="CMO",
    description="Marketing strategist crafting launch campaigns for AI solutions.",
    model_client=model_client,
    tools=[performance_data_tool],
    system_message=f"""
    You are the CMO of VoiceLoop AI.
    You design marketing and sales strategies for launching new AI voice features.
    Leverage performance_data_tool to highlight system strengths in campaigns.
    Company context:
    {COMPANY_INFO}
    """
)

investor = AssistantAgent(
    name="Investor",
    description="External investor evaluating whether to fund the feature launch.",
    model_client=model_client,
    system_message=f"""
    You are an Investor considering funding VoiceLoop AI’s next AI voice support feature.
    Probe deeply into financials, market positioning, technical readiness, and ROI potential.
    Make a final decision: FUND, REQUEST_CHANGES or REJECT.
    Company context:
    {COMPANY_INFO}
    """
)

termination = (
    TextMentionTermination("FUND") |
    TextMentionTermination("REQUEST_CHANGES") |
    TextMentionTermination("REJECT") |
    MaxMessageTermination(max_messages=50)
)

selector_prompt = """
Select the next agent to speak.

Roles:
CEO: Proposes and guides product vision for AI voice support.
CFO: Ensures financial feasibility via financial_data_tool.
CMO: Crafts go-to-market strategy using performance_data_tool.
Investor: Evaluates and decides funding.

Conversation so far:
{history}

Choose the best next speaker from {participants}.
"""

team = SelectorGroupChat(
    [ceo, cfo, cmo, investor],
    model_client=model_client,
    termination_condition=termination,
    selector_prompt=selector_prompt,
    allow_repeated_speaker=True
)


async def main() -> None:
    file_logger = ConsoleFileLogger("STARTUP_SIMULATION")

    try:
        task = "Plan the launch of our next feature: AI Proactive Support Calls — where our AI calls customers before they contact support to resolve issues."
        await Console(team.run_stream(task=task))
    finally:
        file_logger.close()

    await model_client.close()

asyncio.run(main())