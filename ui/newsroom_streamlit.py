import sys
import os
import asyncio
import streamlit as st
from typing import List
import nest_asyncio

# Apply reentrant event loop patch
nest_asyncio.apply()

# Add parent directory to path for imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agents.newsroom import run_newsroom_simulation, NewsCard

# Streamlit page setup
st.set_page_config(
    page_title="AutoGen Newsroom Simulation",
    page_icon="📰",
    layout="wide",
)

st.title("📰 AutoGen Newsroom Simulation")
st.markdown("Press **Run Simulation** to generate and display curated news cards in real time.")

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
metrics_col1, metrics_col2 = st.columns(2)
cards_placeholder = st.empty()

def render_news_card(card: NewsCard, container):
    with container:
        st.subheader(card.headline)
        st.markdown(f"**Source:** {card.source}")
        st.markdown(f"**Fact-Check:** {card.fact_check}")
        st.markdown(f"**Audience Interest:** {card.trending_relevance}")
        st.link_button("Read Full Story", card.url, use_container_width=True)
        st.divider()

if run_button:
    loop = st.session_state.event_loop
    # Reset metrics
    top_headlines_metric = metrics_col1.metric("Top Headlines Fetched", "0")
    curated_metric = metrics_col2.metric("Stories Curated", "0")

    with st.spinner("🤖 Agents working..."):
        progress_bar = st.progress(0, text="Progress")

        async def _runner():
            final_cards_data = None
            step = 0
            async for msg_type, role, content in run_newsroom_simulation():
                step += 1
                progress_bar.progress(min(int((step / 5) * 100), 100))
                if msg_type == "message":
                    with log_container.expander(f"{role} said:", expanded=False):
                        st.markdown(content)
                elif msg_type == "tool_code":
                    with log_container.expander(f"{role} tool call:", expanded=False):
                        st.code(content, language="python")
                elif msg_type == "tool_output":
                    with log_container.expander(f"{role} tool output:", expanded=False):
                        st.json(content)
                elif msg_type == "final_cards":
                    final_cards_data = content
                    curated_metric.metric("Stories Curated", str(len(content)))
                await asyncio.sleep(0.01)
            return final_cards_data

        try:
            final_cards = loop.run_until_complete(_runner())
            progress_bar.empty()
            st.success("Simulation Complete! 🎉")
        except Exception as e:
            st.error(f"Error during simulation: {e}")
            final_cards = None

        if final_cards:
            cols = st.columns(len(final_cards))
            for i, card in enumerate(final_cards):
                render_news_card(card, cols[i])
