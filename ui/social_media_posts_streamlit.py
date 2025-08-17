# ui/social_media_posts_streamlit.py
import sys
import os
import asyncio
import streamlit as st
import nest_asyncio

# Apply reentrant event loop patch
nest_asyncio.apply()

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agents.social_media_posts import (
    run_social_media_simulation,
    NewsAnalysis,
    RedditAnalysis,
    ContentStrategy,
    SocialMediaContent,
    SocialMediaPost,
)

# Streamlit page setup
st.set_page_config(
    page_title="AutoGen Social Media Simulation",
    page_icon="📱",
    layout="wide",
)

st.title("📱 AutoGen Social Media Simulation")
st.markdown("Press **Run Simulation** to generate and display curated social media posts in real time.")

# Sidebar controls
st.sidebar.header("Controls")
if "event_loop" not in st.session_state:
    @st.cache_resource(show_spinner=False)
    def _init_loop():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop
    st.session_state.event_loop = _init_loop()

run_button = st.sidebar.button("🚀 Run Simulation", type="primary")

# Layout placeholders
log_container = st.container()
metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
posts_placeholder = st.empty()

# --- Render helpers ---
def render_post(post: SocialMediaPost, container):
    with container:
        st.subheader(f"{post.platform.capitalize()} Post ({post.post_type.replace('_',' ').title()})")
        st.markdown(post.content)
        st.markdown(f"**Hashtags:** {' '.join(post.hashtags)}")
        st.markdown(f"**Call to Action:** {post.call_to_action}")
        st.markdown(f"**Estimated Engagement:** {post.estimated_engagement}")
        st.divider()

def render_strategy(strategy: ContentStrategy):
    st.subheader("📊 Content Strategy")
    st.markdown(f"**Priority Score:** {strategy.priority_score}/10")
    st.markdown("**Recommended Angles:**")
    st.write(strategy.recommended_angles)
    st.markdown("**Content Themes:**")
    st.write(strategy.content_themes)

if run_button:
    loop = st.session_state.event_loop
    # Reset metrics
    news_metric = metrics_col1.metric("News Articles Analyzed", "0")
    reddit_metric = metrics_col2.metric("Reddit Posts Analyzed", "0")
    posts_metric = metrics_col3.metric("Posts Created", "0")

    with st.spinner("🤖 Agents working..."):
        progress_bar = st.progress(0, text="Progress")

        async def _runner():
            final_content = None
            step = 0
            async for msg_type, role, content in run_social_media_simulation():
                step += 1
                progress_bar.progress(min(int((step / 8) * 100), 100))
                if msg_type == "message":
                    with log_container.expander(f"{role} said:", expanded=False):
                        st.markdown(content)
                elif msg_type == "tool_code":
                    with log_container.expander(f"{role} tool call:", expanded=False):
                        st.code(content, language="python")
                elif msg_type == "tool_output":
                    with log_container.expander(f"{role} tool output:", expanded=False):
                        st.json(content)
                elif msg_type == "news_analysis":
                    news_metric.metric("News Articles Analyzed", str(content.total_found))
                    with log_container.expander(f"{role} News Analysis:", expanded=False):
                        st.json(content.dict())
                elif msg_type == "reddit_analysis":
                    reddit_metric.metric("Reddit Posts Analyzed", str(content.total_found))
                    with log_container.expander(f"{role} Reddit Analysis:", expanded=False):
                        st.json(content.dict())
                elif msg_type == "content_strategy":
                    with log_container.expander(f"{role} Content Strategy:", expanded=False):
                        st.json(content.dict())
                        render_strategy(content)
                elif msg_type == "final_content":
                    posts_metric.metric("Posts Created", str(len(content.posts)))
                    final_content = content
                await asyncio.sleep(0.01)
            return final_content

        try:
            final_content: SocialMediaContent = loop.run_until_complete(_runner())
            progress_bar.empty()
            st.success("Simulation Complete! 🎉")
        except Exception as e:
            st.error(f"Error during simulation: {e}")
            final_content = None

        if final_content:
            st.header("📱 Final Social Media Posts")
            cols = st.columns(len(final_content.posts))
            for i, post in enumerate(final_content.posts):
                render_post(post, cols[i])

            st.subheader("📝 Strategy Summary")
            st.markdown(final_content.content_strategy_summary)
            st.subheader("📅 Suggested Posting Schedule")
            st.markdown(final_content.posting_schedule_suggestion)
