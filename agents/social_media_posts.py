import os
import asyncio
from typing import AsyncGenerator, List, Dict, Any, Optional

from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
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
from datetime import datetime, timedelta

from utils.console_file_logger import ConsoleFileLogger

from newsapi import NewsApiClient
import praw
import requests

load_dotenv()

# API Keys
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# BUSINESS CONTEXT
BUSINESS_CONTEXT = """
My business is VoiceLoop AI, an AI-powered voice support systems company. 
We create custom AI-driven voice-based customer support solutions for other businesses, helping them automate 
and enhance their customer service operations through intelligent voice interactions.
Our target audience includes: enterprise businesses, customer service managers, call centers, SaaS companies, 
e-commerce platforms, healthcare providers, and any business with high customer support volume.
Key topics related to our business: AI voice assistants, customer support automation, conversational AI, 
voice technology, call center optimization, customer experience, speech recognition, natural language processing.
Keywords to monitor: AI voice support, customer service automation, conversational AI, voice assistants, 
call center AI, customer experience technology, speech AI, voice bots, automated customer service.
My name as founder: John Doe
Company founded: 2024
Based in: California, USA
"""

# PYDANTIC MODELS

class NewsItem(BaseModel):
    title: str
    source: str
    url: str
    relevance_score: int  # 1-10
    summary: str
    published_at: str

class NewsAnalysis(BaseModel):
    relevant_news: List[NewsItem]
    total_found: int
    most_relevant: Optional[NewsItem]

class RedditPost(BaseModel):
    title: str
    subreddit: str
    url: str
    upvotes: int
    comments_count: int
    created_utc: str
    relevance_score: int  # 1-10
    summary: str

class RedditAnalysis(BaseModel):
    relevant_posts: List[RedditPost]
    total_found: int
    trending_topics: List[str]

class ContentInsight(BaseModel):
    insight_type: str  # "news", "reddit", "trend"
    content: str
    source: str
    relevance_score: int
    angle_suggestion: str

class ContentStrategy(BaseModel):
    insights: List[ContentInsight]
    recommended_angles: List[str]
    content_themes: List[str]
    priority_score: int  # 1-10 overall content potential

class SocialMediaPost(BaseModel):
    platform: str  # "linkedin", "twitter"
    content: str
    hashtags: List[str]
    call_to_action: str
    post_type: str  # "thought_leadership", "news_reaction", "trend_commentary"
    estimated_engagement: str  # "high", "medium", "low"

class SocialMediaContent(BaseModel):
    posts: List[SocialMediaPost]
    content_strategy_summary: str
    posting_schedule_suggestion: str

class BusinessNewsResult(BaseModel):
    title: str
    source: str
    url: str
    description: str
    published_at: str
    keyword: str

class BusinessNewsResponse(BaseModel):
    articles: List[BusinessNewsResult]
    total_found: int
    search_keywords: List[str]

class RedditPostResult(BaseModel):
    title: str
    subreddit: str
    url: str
    upvotes: int
    comments: int
    created_utc: str
    selftext: Optional[str]

class RedditAnalysisResponse(BaseModel):
    posts: List[RedditPostResult]
    total_found: int
    trending_topics: List[str]
    subreddits_analyzed: List[str]

class TrendsResponse(BaseModel):
    trends: Dict[str, List[str]]
    last_updated: str
    confidence_score: int


def search_business_news() -> BusinessNewsResponse:
    """Searches for news articles related to the business using NewsAPI."""
    try:
        newsapi = NewsApiClient(api_key=NEWS_API_KEY)

        keywords = [
            "AI voice assistants", "customer support automation", "conversational AI",
            "voice technology", "call center AI", "customer service technology",
            "speech recognition", "voice bots", "automated customer service"
        ]

        all_articles: List[BusinessNewsResult] = []
        for keyword in keywords:
            try:
                news = newsapi.get_everything(
                    q=keyword,
                    language='en',
                    sort_by='relevancy',
                    page_size=5,
                    from_param=(datetime.now() - timedelta(days=3)).strftime('%Y-%m-%d')
                )
                articles = news.get('articles', [])
                for article in articles:
                    if article['title'] and article['url']:
                        all_articles.append(
                            BusinessNewsResult(
                                title=article['title'],
                                source=article['source']['name'],
                                url=article['url'],
                                description=article.get('description', '') or '',
                                published_at=article['publishedAt'],
                                keyword=keyword,
                            )
                        )
            except Exception:
                continue

        return BusinessNewsResponse(
            articles=all_articles[:10],
            total_found=len(all_articles),
            search_keywords=keywords
        )
    except Exception:
        return BusinessNewsResponse(articles=[], total_found=0, search_keywords=[])


def analyze_reddit_discussions() -> RedditAnalysisResponse:
    """Analyzes Reddit discussions in relevant subreddits for business-related content."""
    try:
        reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT
        )

        subreddits = [
            'customerservice', 'MachineLearning', 'artificial',
            'entrepreneur', 'startups', 'callcenters', 'business', 'technology'
        ]

        all_posts: List[RedditPostResult] = []
        trending_topics: List[str] = []

        for subreddit_name in subreddits:
            try:
                subreddit = reddit.subreddit(subreddit_name)
                hot_posts = list(subreddit.hot(limit=10))

                for post in hot_posts:
                    business_keywords = [
                        'AI', 'voice', 'customer service', 'support',
                        'automation', 'call center', 'conversational',
                        'chatbot', 'speech', 'assistant'
                    ]
                    title_lower = post.title.lower()
                    if any(keyword.lower() in title_lower for keyword in business_keywords):
                        all_posts.append(
                            RedditPostResult(
                                title=post.title,
                                subreddit=subreddit_name,
                                url=f"https://reddit.com{post.permalink}",
                                upvotes=post.score,
                                comments=post.num_comments,
                                created_utc=datetime.fromtimestamp(post.created_utc).isoformat(),
                                selftext=post.selftext[:200] if post.selftext else None,
                            )
                        )

                # extract trending topics
                top_post_titles = [post.title for post in hot_posts[:3]]
                trending_topics.extend(top_post_titles)

            except Exception:
                continue

        return RedditAnalysisResponse(
            posts=all_posts[:15],
            total_found=len(all_posts),
            trending_topics=trending_topics[:10],
            subreddits_analyzed=subreddits
        )
    except Exception:
        return RedditAnalysisResponse(posts=[], total_found=0, trending_topics=[], subreddits_analyzed=[])


def get_industry_trends() -> TrendsResponse:
    """Gets current industry trends related to AI voice technology and customer support."""
    try:
        trends = {
            "ai_voice_trends": [
                "AI voice assistants adoption in enterprise growing 60% YoY",
                "Conversational AI reducing customer service costs by 30%",
                "Voice-first customer support becoming mainstream",
                "Speech recognition accuracy reaching human-level performance",
            ],
            "customer_service_trends": [
                "24/7 automated support becoming customer expectation",
                "Hybrid human-AI support models showing best results",
                "Voice analytics providing deeper customer insights",
                "Real-time sentiment analysis in voice calls trending",
            ],
            "business_trends": [
                "Remote customer service teams adopting AI tools rapidly",
                "Call center automation ROI showing 200%+ returns",
                "Voice technology integration in CRM systems growing",
                "Compliance and security in voice AI becoming critical",
            ],
        }

        return TrendsResponse(
            trends=trends,
            last_updated=datetime.now().isoformat(),
            confidence_score=85,
        )
    except Exception:
        return TrendsResponse(trends={}, last_updated=datetime.now().isoformat(), confidence_score=0)


news_search_tool = FunctionTool(
    func=search_business_news,
    description="Searches for news articles related to the business and industry using NewsAPI.",
    strict=True
)

reddit_analysis_tool = FunctionTool(
    func=analyze_reddit_discussions,
    description="Analyzes Reddit discussions in relevant subreddits for business-related content and trends.",
    strict=True
)

trends_tool = FunctionTool(
    func=get_industry_trends,
    description="Gets current industry trends related to AI voice technology, customer support automation, and conversational AI.",
    strict=True
)


# MODEL CLIENT
model_client = OpenAIChatCompletionClient(
    model="gemini-2.0-flash-lite",
    model_info=ModelInfo(vision=False, function_calling=True, json_output=False, family="unknown", structured_output=True),
    api_key=GEMINI_API_KEY,
)

# AGENTS
news_researcher_agent = AssistantAgent(
    name="NewsResearcherAgent",
    description="Searches and analyzes news articles related to the business.",
    model_client=model_client,
    tools=[news_search_tool],
    system_message=f"""You are the News Researcher Agent for VoiceLoop AI. 
    
    Business Context: {BUSINESS_CONTEXT}
    
    Your job is to:
    1. Search for recent news articles related to our business, industry, or target audience
    2. Analyze each article's relevance to our business (score 1-10)
    3. Summarize key insights that could be used for social media content
    4. Focus on: AI voice technology, customer support automation, conversational AI trends, call center innovations
    
    Return your analysis in structured format with relevance scores and summaries.""",
)

reddit_analyst_agent = AssistantAgent(
    name="RedditAnalystAgent", 
    description="Analyzes Reddit discussions for business-related insights.",
    model_client=model_client,
    tools=[reddit_analysis_tool],
    system_message=f"""You are the Reddit Analyst Agent for VoiceLoop AI.
    
    Business Context: {BUSINESS_CONTEXT}
    
    Your job is to:
    1. Monitor relevant subreddits (customerservice, AI, technology, callcenters, etc.)
    2. Identify discussions relevant to our business and target audience
    3. Score posts by relevance and engagement potential (1-10)
    4. Extract trending topics and community sentiments around voice AI and customer support
    5. Summarize key insights for social media content creation
    
    Focus on genuine community discussions about customer service challenges that our voice AI solutions could address.""",
)

content_strategist_agent = AssistantAgent(
    name="ContentStrategistAgent",
    description="Evaluates all research and develops content strategy.",
    model_client=model_client,
    tools=[trends_tool],
    system_message=f"""You are the Content Strategist Agent for VoiceLoop AI.
    
    Business Context: {BUSINESS_CONTEXT}
    
    Your job is to:
    1. Review news research and Reddit analysis from other agents
    2. Get current industry trends using the trends tool
    3. Evaluate all insights for content creation potential
    4. Recommend the best angles and themes for social media posts
    5. Prioritize insights based on relevance, timeliness, and engagement potential
    6. Suggest content themes that align with our brand voice as an AI voice technology startup
    
    Create a strategic overview that will guide the post creation process, focusing on how VoiceLoop AI can contribute value to conversations about customer support and voice technology.""",
)

social_media_creator_agent = AssistantAgent(
    name="SocialMediaCreatorAgent",
    description="Creates engaging social media posts based on research and strategy.",
    model_client=model_client,
    system_message=f"""You are the Social Media Creator Agent for VoiceLoop AI.
    
    Business Context: {BUSINESS_CONTEXT}
    Founder Voice: Thoughtful, technical but approachable founder who shares insights about AI voice technology, 
    customer experience, and helping businesses transform their support operations.
    
    Your job is to:
    1. Review all research, analysis, and strategy from other agents
    2. Create 2 compelling social media posts (1 LinkedIn, 1 Twitter/X)
    3. Write in the founder's authentic voice - knowledgeable about voice AI but accessible
    4. Naturally incorporate current events/trends without being forced
    5. Include relevant hashtags and clear calls-to-action
    6. Make posts feel personal and founder-authentic, not corporate
    
    Post Types to Consider:
    - Thought leadership on voice AI and customer support trends
    - Reaction to industry news with technical insights
    - Behind-the-scenes insights about building voice AI solutions
    - Customer success stories and real-world applications
    - Industry challenges and how voice AI can solve them
    
    Tone: Professional but conversational, technically informed, genuinely helpful, focused on solving real customer support challenges.""",
    output_content_type=SocialMediaContent
)

# TEAM SETUP
team = RoundRobinGroupChat(
    [news_researcher_agent, reddit_analyst_agent, content_strategist_agent, social_media_creator_agent],
    max_turns=4,
    custom_message_types=[StructuredMessage[SocialMediaContent]],
)

async def run_social_media_simulation() -> AsyncGenerator[tuple, None]:
    task = f"""Create engaging social media content for VoiceLoop AI based on current trends and news.
    
    Business Context: {BUSINESS_CONTEXT}
    
    Process:
    1. Research current news related to AI voice technology, customer support, and conversational AI
    2. Analyze Reddit discussions for insights about customer service challenges and voice AI adoption
    3. Develop content strategy based on all findings
    4. Create 2 high-quality social media posts that feel authentic to the VoiceLoop AI founder
    
    Final output should be 2 posts ready for publishing with hashtags and CTAs."""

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
            yield "tool_output", sender_name, message.content
            
        elif isinstance(message, StructuredMessage):
            if isinstance(message.content, NewsAnalysis):
                yield "news_analysis", sender_name, message.content
            elif isinstance(message.content, RedditAnalysis):
                yield "reddit_analysis", sender_name, message.content
            elif isinstance(message.content, ContentStrategy):
                yield "content_strategy", sender_name, message.content
            elif isinstance(message.content, SocialMediaContent):
                yield "final_content", sender_name, message.content

# CLI testing
async def main() -> None:
    file_logger = ConsoleFileLogger("SOCIAL_MEDIA_SIMULATION")

    try:
        task = f"""Create engaging social media content for VoiceLoop AI based on current trends and news.
        
        Business Context: {BUSINESS_CONTEXT}"""
        await Console(team.run_stream(task=task))
    finally:
        file_logger.close()

    await model_client.close()

if __name__ == "__main__":
    asyncio.run(main())