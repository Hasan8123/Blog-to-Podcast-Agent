import os
from uuid import uuid4
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.models.openai import OpenAIChat
from agno.tools.firecrawl import FirecrawlTools
from elevenlabs import ElevenLabs
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Streamlit Setup
st.set_page_config(page_title="📰 ➡️ 🎙️ Blog to Podcast", page_icon="🎙️")
st.title("📰 ➡️ 🎙️ Blog to Podcast Agent")

# API Keys (Runtime Input with .env fallback)
st.sidebar.header("🔑 API Keys")
openai_key = st.sidebar.text_input(
    "OpenAI API Key", 
    value=os.getenv("OpenAI_API_Key", ""), 
    type="password"
)
elevenlabs_key = st.sidebar.text_input(
    "ElevenLabs API Key", 
    value=os.getenv("ElevenLabs_API_Key", ""), 
    type="password"
)
firecrawl_key = st.sidebar.text_input(
    "Firecrawl API Key", 
    value=os.getenv("Firecrawl_API_Key", ""), 
    type="password"
)

# Blog URL Input
url = st.text_input("Enter Blog URL:", "")

# Generate Button
is_ready = all([openai_key, elevenlabs_key, firecrawl_key])
if st.button("🎙️ Generate Podcast", disabled=not is_ready):
    if not url.strip():
        st.warning("Please enter a blog URL")
    else:
        with st.spinner("Scraping blog and generating podcast..."):
            try:
                # Set API keys for tools and agents
                os.environ["OPENAI_API_KEY"] = openai_key
                os.environ["FIRECRAWL_API_KEY"] = firecrawl_key
                
                # Create agent for scraping and summarization
                agent = Agent(
                    name="Blog Summarizer",
                    model=OpenAIChat(id="gpt-4o"),
                    tools=[FirecrawlTools()],
                    instructions=[
                        "Scrape the blog URL and create a concise, engaging summary (max 2000 characters) suitable for a podcast.",
                        "The summary should be conversational and capture the main points."
                    ],
                )
                
                # Get summary
                st.info("🔄 Scraping and summarizing...")
                response: RunOutput = agent.run(f"Scrape and summarize this blog for a podcast: {url}")
                summary = response.content if hasattr(response, 'content') else str(response)
                
                if summary:
                    # Initialize ElevenLabs client and generate audio
                    st.info("🎙️ Synthesizing voice...")
                    client = ElevenLabs(api_key=elevenlabs_key)
                    
                    def generate_audio(voice_id):
                        return client.text_to_speech.convert(
                            text=summary,
                            voice_id=voice_id,
                            model_id="eleven_multilingual_v2"
                        )

                    try:
                        # Attempt with primary voice
                        audio_generator = generate_audio("JBFqnCBsd6RMkjVDRZzb")
                        audio_chunks = []
                        for chunk in audio_generator:
                            if chunk:
                                audio_chunks.append(chunk)
                    except Exception as e:
                        # If primary voice fails, try fallback (Rachel/default)
                        st.warning(f"Primary voice failed: {str(e)}. Attempting fallback voice...")
                        try:
                            audio_generator = generate_audio("21m00Tcm4TlvDq8ikWAM") # Rachel (default)
                            audio_chunks = []
                            for chunk in audio_generator:
                                if chunk:
                                    audio_chunks.append(chunk)
                        except Exception as fallback_e:
                            st.error(f"Fallback voice also failed.")
                            raise fallback_e
                    
                    if not audio_chunks:
                        st.error("No audio content generated from ElevenLabs.")
                    else:
                        audio_bytes = b"".join(audio_chunks)
                        
                        # Display audio
                        st.success("Podcast generated! 🎧")
                        st.audio(audio_bytes, format="audio/mp3")
                        
                        # Download button
                        st.download_button(
                            "Download Podcast",
                            audio_bytes,
                            "podcast.mp3",
                            "audio/mp3"
                        )
                        
                        # Show summary
                        with st.expander("📄 Podcast Summary"):
                            st.write(summary)
                else:
                    st.error("Failed to generate summary. The scraper might have missed the content.")
                    
            except Exception as e:
                # Special handling for ElevenLabs API errors to see the body
                if "ApiError" in str(type(e)):
                    st.error("🔴 ElevenLabs API Error detected.")
                    if hasattr(e, 'body'):
                        st.json(e.body)
                    else:
                        st.error(f"Error Details: {str(e)}")
                else:
                    st.error(f"Error during processing: {str(e)}")
                    st.exception(e)
