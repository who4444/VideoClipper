import streamlit as st
import requests
import os
from typing import List, Dict, Any
from video_player import (
    display_video_with_timestamps,
    extract_timestamps_from_sources,
    format_time
)

st.set_page_config(
    page_title="WhoLM - AI-Powered Video & Document Q&A",
    layout="wide",
    initial_sidebar_state="expanded"
)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

class WhoLMClient:
    def __init__(self, base_url: str = BACKEND_URL):
        self.base_url = base_url

    def get_upload_url(self, filename: str, content_type: str) -> Dict[str, Any]:
        data = {"filename": filename, "content_type": content_type}
        response = requests.post(f"{self.base_url}/upload/get-url", json=data, timeout=30)
        return response.json()

    def process_uploaded_file(self, content_id: str, name: str) -> Dict[str, Any]:
        data = {"content_id": content_id, "name": name}
        response = requests.post(f"{self.base_url}/upload/process", json=data, timeout=30)
        return response.json()

    def ask_question(self, question: str, session_id: str = None,
                     content_id: str = None) -> Dict[str, Any]:
        data = {"question": question}
        if session_id:
            data["session_id"] = session_id
        if content_id:
            data["content_id"] = content_id
        response = requests.post(f"{self.base_url}/chat", json=data, timeout=180)
        return response.json()

    def get_uploaded_content(self) -> List[Dict[str, Any]]:
        response = requests.get(f"{self.base_url}/content", timeout=30)
        return response.json()

    def delete_content(self, content_id: str) -> Dict[str, Any]:
        response = requests.delete(f"{self.base_url}/content/{content_id}", timeout=30)
        return response.json()

    def upload_youtube_video(self, youtube_url: str) -> Dict[str, Any]:
        data = {"youtube_url": youtube_url}
        response = requests.post(f"{self.base_url}/upload/youtube", json=data, timeout=30)
        return response.json()

    def get_sessions(self) -> List[Dict[str, Any]]:
        response = requests.get(f"{self.base_url}/sessions", timeout=30)
        return response.json()

    def get_chat_history(self, session_id: str) -> List[Dict[str, Any]]:
        response = requests.get(
            f"{self.base_url}/chat/history/{session_id}",
            timeout=30,
        )
        return response.json()

def main():
    if "backend_url" not in st.session_state:
        st.session_state.backend_url = BACKEND_URL
    client = WhoLMClient(st.session_state.backend_url)

    st.title("WhoLM - AI-Powered Video & Document Q&A")
    st.markdown("""
    Upload videos or documents to cloud storage and ask questions about their content using advanced AI.
    """)

    with st.sidebar:
        st.header("📁 Upload Content")

        # Single file uploader
        uploaded_file = st.file_uploader(
            "Choose a file to upload",
            type=["mp4", "avi", "mov", "pdf", "txt", "docx"]
        )

        if uploaded_file is not None:
            content_type = uploaded_file.type

            if st.button("📤 Upload File", use_container_width=True, key="upload_btn"):
                with st.spinner("Uploading..."):
                    try:
                        url_response = client.get_upload_url(uploaded_file.name, content_type)
                        if not url_response.get("upload_url"):
                            st.error("Failed to get upload URL")
                        else:
                            upload_response = requests.put(
                                url_response["upload_url"],
                                data=uploaded_file.getvalue(),
                                headers={"Content-Type": content_type},
                                timeout=300,
                            )

                            if upload_response.status_code == 200:
                                with st.spinner("Processing file..."):
                                    process_response = client.process_uploaded_file(
                                        url_response["content_id"],
                                        uploaded_file.name
                                    )
                                    if process_response.get("success"):
                                        st.success("File uploaded and processing started!")
                                        st.session_state.clear_file_upload = True
                                    else:
                                        st.error(f"Processing failed: {process_response.get('error', 'Unknown error')}")
                            else:
                                st.error("Failed to upload file to cloud storage")

                    except Exception as e:
                        st.error(f"Failed to upload file: {str(e)}")

        st.divider()

        # YouTube input
        st.subheader("🎥 YouTube Video")
        youtube_url = st.text_input(
            "Paste YouTube link",
            placeholder="https://www.youtube.com/watch?v=...",
            key="youtube_input"
        )

        if youtube_url and st.button("📥 Add YouTube Video", use_container_width=True, key="youtube_btn"):
            with st.spinner("Processing YouTube video..."):
                try:
                    response = client.upload_youtube_video(youtube_url)
                    if response.get("success"):
                        st.success("YouTube video processing started!")
                        st.rerun()
                    else:
                        st.error(f"Failed: {response.get('error', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")

        st.divider()

        # Sessions panel
        st.subheader("💬 Previous Sessions")
        try:
            sessions = client.get_sessions()
            if not isinstance(sessions, list):
                sessions = []
            if sessions:
                for session in sessions:
                    session_id = session.get("session_id")
                    topic = session.get("topic", "General Chat")
                    last_msg = session.get("recent_message", "No messages")

                    col1, col2 = st.columns([4, 1])
                    with col1:
                        if st.button(
                            f"📝 {topic}\n{last_msg[:30]}...",
                            key=f"session_{session_id}",
                            use_container_width=True
                        ):
                            try:
                                history = client.get_chat_history(session_id)
                                if not isinstance(history, list):
                                    history = []
                                st.session_state.messages = [
                                    {
                                        "role": message.get("role", "assistant"),
                                        "content": message.get("content", ""),
                                    }
                                    for message in history
                                    if message.get("role") in {"user", "assistant"}
                                ]
                            except Exception:
                                st.session_state.messages = []
                            st.session_state.session_id = session_id
                            st.rerun()
                    with col2:
                        if st.button("✕", key=f"close_{session_id}"):
                            pass  # Could add delete session functionality
            else:
                st.info("No previous sessions yet.")
        except Exception as e:
            st.warning(f"Could not load sessions: {str(e)}")

        st.divider()

        st.header("⚙️ Settings")
        backend_url = st.text_input(
            "Backend URL",
            value=st.session_state.backend_url,
            key="backend_url_input",
        )
        if backend_url != st.session_state.backend_url:
            if st.button("Apply Backend URL", use_container_width=True):
                st.session_state.backend_url = backend_url
                st.rerun()

        if st.button("➕ New Chat Session", use_container_width=True):
            st.session_state.session_id = None
            st.session_state.messages = []
            st.rerun()

    # Uploaded content section
    st.header("📚 Uploaded Content")

    content_list = []
    try:
        content_list = client.get_uploaded_content()
        if not isinstance(content_list, list):
            content_list = []
        if content_list:
            cols = st.columns(3)
            for i, content in enumerate(content_list):
                with cols[i % 3]:
                    with st.container(border=True):
                        content_type = content.get("type", "Unknown")
                        name = content.get("name", "Unnamed")
                        upload_time = content.get("upload_time", "Unknown")
                        status = content.get("status", "Unknown")

                        st.markdown(f"**{name}**")
                        if status == "completed":
                            st.caption(f"Status: {status}")

                        content_id = content.get("id") or content.get("content_id")
                        if st.button("🗑️ Delete", key=f"delete_{content_id}_{i}", use_container_width=True):
                            try:
                                delete_response = client.delete_content(content_id)
                                if delete_response.get("success"):
                                    st.success("Content deleted!")
                                    st.rerun()
                                else:
                                    st.error("Failed to delete content")
                            except Exception as e:
                                st.error(f"Error deleting content: {str(e)}")
        else:
            st.info("No content uploaded yet.")

    except Exception as e:
        st.warning(f"Could not load content list: {str(e)}")

    st.divider()

    # Main chat area
    st.header("💭 Chat")

    completed_content = [c for c in content_list if c.get("status") == "completed"]
    content_options = [None] + [
        c.get("content_id") or c.get("id") for c in completed_content
    ]

    def content_scope_label(content_id):
        if not content_id:
            return "All uploaded content"
        for item in completed_content:
            if (item.get("content_id") or item.get("id")) == content_id:
                return f"{item.get('name', 'Untitled')} ({item.get('type', 'content')})"
        return content_id

    if (
        "content_scope" in st.session_state
        and st.session_state.content_scope not in content_options
    ):
        st.session_state.content_scope = None

    selected_content_id = st.selectbox(
        "Search scope",
        options=content_options,
        format_func=content_scope_label,
        key="content_scope",
        help="Limit retrieval to one uploaded video or document.",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = None

    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if "sources" in message and message["sources"]:
                    with st.expander("View Sources"):
                        for source in message["sources"]:
                            st.write(f"**{source.get('type', 'Source')}:** {source.get('content', '')[:200]}...")

    if prompt := st.chat_input("Ask a question about your uploaded content...", key="main_chat_input"):
        if not st.session_state.messages:
            st.session_state.messages = []

        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.write(prompt)

        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = client.ask_question(
                            prompt,
                            st.session_state.session_id,
                            selected_content_id,
                        )

                        if response.get("success"):
                            answer = response.get("answer", "No answer provided")
                            sources = response.get("sources", [])
                            session_id = response.get("session_id")

                            if session_id and not st.session_state.session_id:
                                st.session_state.session_id = session_id

                            st.write(answer)

                            if sources:
                                with st.expander("📚 View Sources with Timestamps"):
                                    # Get content list for video matching
                                    try:
                                        content_list = client.get_uploaded_content()
                                        if not isinstance(content_list, list):
                                            content_list = []
                                    except Exception:
                                        content_list = []

                                    # Extract timestamps from sources
                                    timestamps = extract_timestamps_from_sources(sources)
                                    source_video_ids = {
                                        (source.get("metadata") or {}).get("video_id")
                                        for source in sources
                                    }

                                    player_content = None
                                    if selected_content_id:
                                        player_content = next(
                                            (
                                                content
                                                for content in content_list
                                                if (content.get("content_id") or content.get("id"))
                                                == selected_content_id
                                            ),
                                            None,
                                        )
                                    if player_content is None:
                                        player_content = next(
                                            (
                                                content
                                                for content in content_list
                                                if content.get("type") == "youtube_video"
                                                and any(
                                                    video_id
                                                    and video_id.split("_")[-1]
                                                    in (content.get("youtube_url") or "")
                                                    for video_id in source_video_ids
                                                )
                                            ),
                                            None,
                                        )
                                    if player_content is None and not selected_content_id:
                                        player_content = next(
                                            (
                                                content
                                                for content in content_list
                                                if content.get("type") == "youtube_video"
                                            ),
                                            None,
                                        )

                                    if (
                                        player_content
                                        and player_content.get("type") == "youtube_video"
                                        and player_content.get("youtube_url")
                                        and timestamps
                                    ):
                                        st.subheader("🎬 Video Player")
                                        display_video_with_timestamps(
                                            {
                                                "type": "youtube",
                                                "url": player_content["youtube_url"],
                                            },
                                            timestamps=timestamps,
                                        )
                                        st.divider()

                                    # Display all sources in detail
                                    st.subheader("All Sources")
                                    for i, source in enumerate(sources, 1):
                                        source_type = source.get("type", "Unknown")
                                        content = source.get("content", "")
                                        metadata = source.get("metadata") or {}

                                        col1, col2 = st.columns([3, 1])
                                        with col1:
                                            st.write(f"**Source {i}: {source_type.title()}**")
                                            if content:
                                                st.write(content[:500] + "..." if len(content) > 500 else content)
                                        with col2:
                                            if metadata and metadata.get("timestamp"):
                                                st.metric("Timestamp", format_time(metadata.get("timestamp", 0)))

                                        if metadata:
                                            with st.expander("View Metadata"):
                                                st.json(metadata)

                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": sources
                            })

                        else:
                            error_msg = response.get("error", "Unknown error occurred")
                            st.error(f"Error: {error_msg}")
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": f"Error: {error_msg}"
                            })

                    except Exception as e:
                        st.error(f"Failed to get response: {str(e)}")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"Error: {str(e)}"
                        })

    st.divider()
    st.markdown("""
    <div style='text-align: center; color: gray; font-size: 0.8em;'>
        WhoLM - AI-Powered Video and Document Analysis
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
