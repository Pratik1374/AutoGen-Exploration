import os
import asyncio
from typing import AsyncGenerator, List, Dict, Any

from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from autogen_core.tools import FunctionTool
from autogen_agentchat.messages import (
    StructuredMessage,
    TextMessage,
    ToolCallRequestEvent,
    ToolCallExecutionEvent,
)
from autogen_agentchat.base import TaskResult

from pydantic import BaseModel

from utils.console_file_logger import ConsoleFileLogger

from newsapi import NewsApiClient
import wikipedia
import praw

load_dotenv()

# API Keys
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
# Reddit API
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPEN_ROUTER_API_KEY = os.getenv("OPEN_ROUTER_API_KEY")


# TOOLS IMPLEMENTATION

def fetch_top_headlines() -> List[Dict[str, Any]]:
    """
    Fetches the latest top headlines from NewsAPI.
    """
    try:
        newsapi = NewsApiClient(api_key=NEWS_API_KEY)
        top_headlines = newsapi.get_top_headlines(language='en', country='us')
        articles = top_headlines.get('articles', [])
        return [{"title": article['title'], "source": article['source']['name'], "url": article['url']} for article in articles[:4]]
    except Exception as e:
        return [{"error": str(e)}]


def fact_check_statement(statement: str) -> Dict[str, Any]:
    """
    Validates a claim or headline by querying Wikipedia.
    """
    try:
        # Search for a relevant Wikipedia page
        search_results = wikipedia.search(statement)
        if not search_results:
            return {
                "claim": statement,
                "verdict": "UNCERTAIN",
                "source": "Wikipedia",
                "summary": "No relevant Wikipedia page found."
            }
        
        # Get the summary of the most relevant page
        page_summary = wikipedia.summary(search_results[0], sentences=3)
        return {
            "claim": statement,
            "verdict": "NEUTRAL",
            "source": "Wikipedia",
            "summary": page_summary
        }
    except wikipedia.exceptions.DisambiguationError as e:
        return {
            "claim": statement,
            "verdict": "AMBIGUOUS",
            "source": "Wikipedia",
            "summary": f"The statement is ambiguous. Options: {e.options}"
        }
    except wikipedia.exceptions.PageError:
        return {
            "claim": statement,
            "verdict": "UNCERTAIN",
            "source": "Wikipedia",
            "summary": "Could not find a Wikipedia page for this statement."
        }
    except Exception as e:
        return {
            "claim": statement,
            "verdict": "ERROR",
            "source": "Wikipedia",
            "summary": str(e)
        }


def fetch_audience_trends() -> List[str]:
    """
    Fetches current trending topics from the Reddit API (r/popular).
    """
    try:
        reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT
        )
        
        trending_posts = reddit.subreddit('popular').hot(limit=5)
        return [f"#{post.title.replace(' ', '')[:20]}" for post in trending_posts]
    except Exception as e:
        return [f"Error fetching Reddit trends: {str(e)}"]

# Wrap as FunctionTools
news_tool = FunctionTool(
    func=fetch_top_headlines,
    description="Fetches the latest top news headlines from NewsAPI."
)

factcheck_tool = FunctionTool(
    func=fact_check_statement,
    description="Fact-checks a news headline or claim using Wikipedia."
)

audience_tool = FunctionTool(
    func=fetch_audience_trends,
    description="Fetches top trending topics from Reddit."
)


# STRUCTURED OUTPUT

class NewsCard(BaseModel):
    headline: str
    source: str
    url: str
    fact_check: str
    trending_relevance: str


class NewsFrontPage(BaseModel):
    cards: List[NewsCard]


# MODEL CLIENT
model_client = OpenAIChatCompletionClient(
    model="gemini-2.0-flash-lite",
    model_info=ModelInfo(vision=False, function_calling=True, json_output=False, family="unknown", structured_output=True),
    api_key=GEMINI_API_KEY,
)

# # OPEN ROUTER
# model_client =  OpenAIChatCompletionClient(
#     base_url="https://openrouter.ai/api/v1",
#     model="google/gemini-2.0-flash-exp:free",
#     api_key=OPEN_ROUTER_API_KEY,
#     model_info=ModelInfo(vision=False, function_calling=True, json_output=False, family="deepseek", structured_output=True),
# )

# AGENTS

breaking_news_agent = AssistantAgent(
    name="BreakingNewsAgent",
    description="Fetches top headlines from NewsAPI.",
    model_client=model_client,
    tools=[news_tool],
    system_message="You are the Breaking News Agent. Your job is to fetch top headlines using the news_tool."
)

fact_checker_agent = AssistantAgent(
    name="FactCheckerAgent",
    description="Fact-checks stories against Wikipedia.",
    model_client=model_client,
    tools=[factcheck_tool],
    system_message="You are the Fact-Checker Agent. Verify claims and headlines using factcheck_tool."
)

audience_analyst_agent = AssistantAgent(
    name="AudienceAnalystAgent",
    description="Analyzes audience interest by fetching Reddit trends.",
    model_client=model_client,
    tools=[audience_tool],
    system_message="You are the Audience Analyst Agent. Fetch and interpret Reddit trends using audience_tool."
)

editor_in_chief_agent = AssistantAgent(
    name="EditorInChiefAgent",
    description="Decides which stories go on the front page.",
    model_client=model_client,
    system_message="You are the Editor-in-Chief Agent. Select the most relevant, fact-checked, trending stories."
)

publisher_agent = AssistantAgent(
    name="FinalPublisherAgent",
    description="Generates final 4 news cards in structured JSON format.",
    model_client=model_client,
    system_message=(
        "You are the Final Publisher Agent. Your only task is to return the final curated news front page. "
        "Return exactly 4 news cards in JSON format using the NewsFrontPage schema."
    ),
    output_content_type=NewsFrontPage
)


termination = TextMentionTermination("DONE")

team = RoundRobinGroupChat(
    [breaking_news_agent, fact_checker_agent, audience_analyst_agent, editor_in_chief_agent, publisher_agent],
    max_turns=5,
    custom_message_types=[StructuredMessage[NewsFrontPage]] 
)


async def run_newsroom_simulation() -> AsyncGenerator[tuple, None]:
    task = "Curate today's front page."

    async for message in team.run_stream(task=task):

        if isinstance(message, TaskResult):
            continue

        sender_name = message.source.replace("Agent", "") if message.source else "System"

        if isinstance(message, TextMessage):
            yield "message", sender_name, message.content
        
        elif isinstance(message, ToolCallRequestEvent):
            tool_calls_str = ""
            for tool_call in message.content:
                tool_calls_str += f"```python\n# Calling tool: {tool_call.name}\n{tool_call.arguments}\n```\n"
            yield "tool_code", sender_name, tool_calls_str.strip()
            
        elif isinstance(message, ToolCallExecutionEvent):
            # Also yield the output of the tool execution for better UI feedback
            yield "tool_output", sender_name, message.content
            
        elif isinstance(message, StructuredMessage) and isinstance(message.content, NewsFrontPage):
            yield "final_cards", sender_name, message.content.cards


# CLI testing
async def main() -> None:
    file_logger = ConsoleFileLogger("NEWSROOM_SIMULATION")

    try:
        task = "Curate today's front page."
        await Console(team.run_stream(task=task))
    finally:
        file_logger.close()

    await model_client.close()

if __name__ == "__main__":
    asyncio.run(main())